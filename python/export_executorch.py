"""
Exports Beat This! checkpoints to ExecuTorch .pte files and checks them against eager PyTorch.

Steps, per checkpoint:
  0. Unless --no-patch, swap in the export-friendly modules of export_patches.py (same math).
  1. torch.export with a dynamic time dimension (up to the 1500-frame chunk size) and check the
     exported program against the eager model.
  2. Lower to XNNPACK (and optionally Core ML), print what was delegated, save the .pte, then run
     the .pte with the ExecuTorch Python runtime on a real audio file through the original
     chunking + "minimal" postprocessing, and compare logits, beat times and speed with eager.

It also writes reference data for the C++ tests into the output folder:
  audio.npy                 (frames, channels) float32 decoded audio file
  audio_sample_rate.txt     its sample rate
  signal_22050.npy          mono float32 waveform resampled to 22050 Hz (input of the spectrogram)
  spect.npy                 (frames, 128) log-mel spectrogram of the whole file
  chunk_starts.txt          start frames of the model input chunks (split_piece), can be negative
  <ckpt>_chunk_input.npy    (1, 1500, 128) first model input chunk
  <ckpt>_chunk_beat.npy     (1, 1500) eager beat logits for that chunk
  <ckpt>_chunk_downbeat.npy (1, 1500) eager downbeat logits for that chunk
  <ckpt>_beat_logits.npy, <ckpt>_downbeat_logits.npy  (frames,) eager whole-file logits
  <ckpt>_beats.txt, <ckpt>_downbeats.txt  eager beat/downbeat times in seconds

Each .pte also carries metadata as constant methods (see metadata()): beat_this_pte_version, the
preprocessing parameters the model expects, the checkpoint name and SHA-256, and the versions it was
made with. The C++ library checks beat_this_pte_version and the preprocessing parameters on load.

Run with the project venv (executorch + matching torch, beat_this installed editable):
    _venv/bin/python python/export_executorch.py [--checkpoints small0 final0] [--backends xnnpack coreml]
"""

import argparse
import hashlib
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

# beat_this.preprocessing imports torchaudio at module level, but only its LogMelSpect needs it,
# and torchaudio is not released for current torch. We use python/logmel.py instead.
sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))

from beat_this.inference import load_model, split_piece, split_predict_aggregate  # noqa: E402
from beat_this.model.postprocessor import Postprocessor  # noqa: E402
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (  # noqa: E402
    XnnpackPartitioner,
)
from executorch.devtools.backend_debug import get_delegation_info  # noqa: E402
from executorch.exir import to_edge_transform_and_lower  # noqa: E402
from importlib.metadata import version as package_version  # noqa: E402
from executorch.runtime import Runtime  # noqa: E402
from torch.export import Dim, export  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import export_patches  # noqa: E402
import logmel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO = ROOT / "_submodules/beat_this/tests/It Don't Mean A Thing - Kings of Swing.mp3"
CHUNK = 1500
BORDER = 6
# Bump when the .pte contract changes (inputs, outputs, preprocessing, metadata meaning); the C++
# library refuses files with another version.
PTE_VERSION = 1


def git_commit(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def checkpoint_sha256(ckpt: str) -> str:
    # where beat_this.inference.load_checkpoint (torch.hub) caches the named checkpoints
    path = Path(torch.hub.get_dir()) / "checkpoints" / f"beat_this-{ckpt}.ckpt"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "unknown"


def metadata(ckpt: str, backend: str) -> dict:
    """Constant methods stored in the .pte next to forward. Each returns one int, float or string."""
    return {
        "beat_this_pte_version": PTE_VERSION,
        # what the model expects (the C++ library checks these against its own preprocessing)
        "sample_rate": logmel.SAMPLE_RATE,
        "fft_size": logmel.N_FFT,
        "hop_length": logmel.HOP_LENGTH,
        "num_mels": logmel.N_MELS,
        "mel_f_min": float(logmel.F_MIN),
        "mel_f_max": float(logmel.F_MAX),
        "log_multiplier": float(logmel.LOG_MULTIPLIER),
        "max_frames": CHUNK,
        "chunk_border": BORDER,
        # provenance
        "checkpoint": ckpt,
        "checkpoint_sha256": checkpoint_sha256(ckpt),
        "backend": backend,
        "beat_this_commit": git_commit(ROOT / "_submodules/beat_this"),
        "exporter_commit": git_commit(ROOT),
        "torch_version": torch.__version__,
        "executorch_version": package_version("executorch"),
    }


class TupleOutput(torch.nn.Module):
    """BeatThis returns a dict; return a (beat, downbeat) tuple so the .pte has 2 plain outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spect):
        out = self.model(spect)
        return out["beat"], out["downbeat"]


class PteModel:
    """Makes a loaded ExecuTorch method look like the BeatThis model to split_predict_aggregate."""

    def __init__(self, method):
        self.method = method

    def __call__(self, x):
        beat, downbeat = self.method.execute([x.contiguous()])
        return {"beat": beat, "downbeat": downbeat}


def load_signal(path: Path) -> tuple[np.ndarray, int, np.ndarray]:
    """Returns the decoded audio (frames, channels), its sample rate, and the mono 22050 Hz signal."""
    # same as beat_this Audio2Frames.signal2spect: mono by mean, soxr to 22050 Hz
    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    signal = audio.mean(1)
    if sr != logmel.SAMPLE_RATE:
        signal = soxr.resample(signal, in_rate=sr, out_rate=logmel.SAMPLE_RATE)
    return audio, sr, signal.astype(np.float32)


def predict(model, spect):
    with torch.inference_mode():
        pred = split_predict_aggregate(
            spect=spect, chunk_size=CHUNK, border_size=BORDER, overlap_mode="keep_first", model=model
        )
    return pred["beat"].float(), pred["downbeat"].float()


def time_it(fn, n):
    fn()  # warm-up
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1000


def compare_beats(name, a, b):
    if len(a) == len(b) and np.array_equal(a, b):
        return f"{name}: identical ({len(a)})"
    n = min(len(a), len(b))
    md = np.abs(a[:n] - b[:n]).max() if n else 0.0
    return f"{name}: DIFFERENT, eager {len(a)} vs pte {len(b)}, max diff of first {n}: {md:.3f} s"


def lower(ep, partitioners, out_path: Path, constant_methods: dict):
    edge = to_edge_transform_and_lower(ep, partitioner=partitioners, constant_methods=constant_methods)
    info = get_delegation_info(edge.exported_program().graph_module)
    print(f"  delegated nodes: {info.num_delegated_nodes}, non-delegated: {info.num_non_delegated_nodes}, "
          f"delegated subgraphs: {info.num_delegated_subgraphs}")
    non_delegated = sorted(
        ((b.op_type, b.non_delegated) for b in info.delegation_by_operator.values() if b.non_delegated),
        key=lambda x: -x[1],
    )
    if non_delegated:
        print("  ops NOT delegated (run on the portable/optimized kernels):")
        for op, n in non_delegated:
            print(f"    {op}: {n}")
    et = edge.to_executorch()
    out_path.write_bytes(et.buffer)
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def evaluate_pte(rt, pte_path, eager_model, spect, chunk_in, eager_chunk, eager_logits, eager_beats, n_time):
    prog = rt.load_program(pte_path)
    method = prog.load_method("forward")
    pte = PteModel(method)

    beat, downbeat = method.execute([chunk_in])
    print(f"  chunk logits max abs diff vs eager: beat {(beat - eager_chunk[0]).abs().max():.2e}, "
          f"downbeat {(downbeat - eager_chunk[1]).abs().max():.2e}")
    short = chunk_in[:, :300]
    with torch.inference_mode():
        e_short = eager_model(short)
    p_short = pte(short)
    print(f"  300-frame input max abs diff: {(p_short['beat'] - e_short[0]).abs().max():.2e}")

    p_logits = predict(pte, spect)
    print(f"  whole file logits max abs diff: beat {(p_logits[0] - eager_logits[0]).abs().max():.2e}, "
          f"downbeat {(p_logits[1] - eager_logits[1]).abs().max():.2e}")
    p_beats = Postprocessor(type="minimal")(*p_logits)
    print("  " + compare_beats("beats", eager_beats[0], p_beats[0]))
    print("  " + compare_beats("downbeats", eager_beats[1], p_beats[1]))

    ms = time_it(lambda: pte(chunk_in), n_time)
    print(f"  time per 1500-frame chunk (30 s of audio): {ms:.1f} ms")
    return ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", default=["small0", "final0"])
    ap.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    ap.add_argument("--out", type=Path, default=ROOT / "_export")
    ap.add_argument(
        "--backends",
        nargs="+",
        default=["xnnpack"],
        choices=["xnnpack", "coreml"],
        help="coreml (macOS) needs coremltools with its native libs, which have no Python 3.14 wheels yet",
    )
    ap.add_argument("--n-time", type=int, default=10, help="timed runs per measurement")
    ap.add_argument(
        "--reference-only",
        action="store_true",
        help="only write the reference data (eager), don't export .pte files",
    )
    ap.add_argument(
        "--no-patch",
        action="store_true",
        help="export the original modules instead of the export_patches.py replacements",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    audio, sr, signal = load_signal(args.audio)
    np.save(args.out / "audio.npy", audio.astype(np.float32))
    (args.out / "audio_sample_rate.txt").write_text(f"{sr}\n")
    np.save(args.out / "signal_22050.npy", signal)
    spect = logmel.LogMelSpect()(torch.from_numpy(signal))
    np.save(args.out / "spect.npy", spect.numpy())
    _, starts = split_piece(spect, CHUNK, border_size=BORDER, avoid_short_end=True)
    np.savetxt(args.out / "chunk_starts.txt", starts, fmt="%d")
    print(f"audio: {args.audio.name}, {len(signal) / logmel.SAMPLE_RATE:.1f} s, spectrogram {tuple(spect.shape)}")
    # the first chunk exactly as split_piece makes it: 6 frames of zero padding, then 1494 frames
    chunk_in = torch.nn.functional.pad(spect[: CHUNK - BORDER], (0, 0, BORDER, 0)).unsqueeze(0)

    rt = Runtime.get()
    print(f"ExecuTorch runtime backends: {list(rt.backend_registry.registered_backend_names)}")

    results = {}
    for ckpt in args.checkpoints:
        print(f"\n=== {ckpt} ===")
        model = load_model(ckpt)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {n_params / 1e6:.1f} M parameters")
        wrapped = TupleOutput(model).eval()
        if not args.no_patch:
            # eager references and timing stay on the original model; only the export is patched
            to_export = TupleOutput(export_patches.patch_model(load_model(ckpt))).eval()
            with torch.inference_mode():
                d = max((a - b).abs().max().item() for a, b in zip(to_export(chunk_in), wrapped(chunk_in)))
            print(f"  export_patches applied, patched vs original eager: max abs diff {d:.2e}")
        else:
            to_export = wrapped

        # eager references
        with torch.inference_mode():
            eager_chunk = wrapped(chunk_in)
        eager_logits = predict(model, spect)
        eager_beats = Postprocessor(type="minimal")(*eager_logits)
        print(f"  eager: {len(eager_beats[0])} beats, {len(eager_beats[1])} downbeats")
        np.save(args.out / f"{ckpt}_chunk_input.npy", chunk_in.numpy())
        np.save(args.out / f"{ckpt}_chunk_beat.npy", eager_chunk[0].numpy())
        np.save(args.out / f"{ckpt}_chunk_downbeat.npy", eager_chunk[1].numpy())
        np.save(args.out / f"{ckpt}_beat_logits.npy", eager_logits[0].numpy())
        np.save(args.out / f"{ckpt}_downbeat_logits.npy", eager_logits[1].numpy())
        np.savetxt(args.out / f"{ckpt}_beats.txt", eager_beats[0], fmt="%.6f")
        np.savetxt(args.out / f"{ckpt}_downbeats.txt", eager_beats[1], fmt="%.6f")
        with torch.inference_mode():
            eager_ms = time_it(lambda: wrapped(chunk_in), args.n_time)
        print(f"  eager time per 1500-frame chunk: {eager_ms:.1f} ms")

        if args.reference_only:
            continue

        # Step 1: torch.export
        print("Step 1: torch.export")
        t = time.perf_counter()
        ep = export(
            to_export,
            (chunk_in,),
            dynamic_shapes={"spect": {1: Dim("T", min=2, max=CHUNK)}},
        )
        print(f"  exported in {time.perf_counter() - t:.1f} s")
        with torch.inference_mode():
            for T in (CHUNK, 300):
                exp_out = ep.module()(chunk_in[:, :T])
                ref = to_export(chunk_in[:, :T])
                d = max((a - b).abs().max().item() for a, b in zip(exp_out, ref))
                print(f"  exported vs eager, T={T}: max abs diff {d:.2e}")

        # Step 2: lower, run, compare
        results[ckpt] = {"eager": eager_ms}
        for bname in args.backends:
            if bname == "coreml":
                import coremltools as ct
                from executorch.backends.apple.coreml.compiler import CoreMLBackend
                from executorch.backends.apple.coreml.partition import CoreMLPartitioner

                # fp32 on CPU+GPU: matches eager like XNNPACK does. The default (fp16, compute
                # unit ALL) is faster on the GPU but changes the logits by ~0.05, and the Neural
                # Engine (fp16 only) was erratic for this model: ANE compile failures, slow runs.
                specs = CoreMLBackend.generate_compile_specs(
                    compute_precision=ct.precision.FLOAT32,
                    compute_unit=ct.ComputeUnit.CPU_AND_GPU,
                    minimum_deployment_target=ct.target.macOS15,
                )
                partitioners = [CoreMLPartitioner(compile_specs=specs)]
            else:
                partitioners = [XnnpackPartitioner()]
            print(f"Step 2: lower to {bname}")
            t = time.perf_counter()
            pte_path = args.out / f"beat_this_{ckpt}_{bname}.pte"
            meta = metadata(ckpt, bname)
            lower(ep, partitioners, pte_path, meta)
            prog = rt.load_program(pte_path)
            for name, value in meta.items():
                stored = prog.load_method(name).execute([])[0]
                assert stored == value, f"metadata {name}: stored {stored!r}, expected {value!r}"
            print(f"  metadata: {meta['checkpoint']}, {meta['backend']}, executorch {meta['executorch_version']}")
            print(f"  lowered in {time.perf_counter() - t:.1f} s")
            results[ckpt][bname] = evaluate_pte(
                rt, pte_path, wrapped, spect, chunk_in, eager_chunk, eager_logits, eager_beats, args.n_time
            )

    print("\n=== time per 1500-frame chunk (ms) ===")
    for ckpt, r in results.items():
        print(f"  {ckpt}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items()))


if __name__ == "__main__":
    main()

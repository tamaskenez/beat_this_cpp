#!/bin/bash -e

# Arguments other than --use-deployer are forwarded to `conan install`, e.g. `-s os.version=11.0`.
use_deployer=0
extra_args=()
for arg in "$@"; do
	if [[ "$arg" == "--use-deployer" ]]; then
		use_deployer=1
	else
		extra_args+=("$arg")
	fi
done

deployer_flags=()
if [[ $use_deployer -eq 1 ]]; then
	deployer_flags=(--deployer=full_deploy --deployer-folder=_d)
fi

for build_type in Debug Release; do
	conan install conanfile.txt \
		-b missing \
		-pr:b default \
		-of _d/cmake \
		"${deployer_flags[@]}" \
		-s build_type=${build_type} \
		"${extra_args[@]}"
done

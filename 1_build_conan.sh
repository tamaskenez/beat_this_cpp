#!/bin/bash -e

UNAME_S=$(uname -s)
if [[ $UNAME_S == "Linux" ]]; then
	cppstd=gnu23
elif [[ $UNAME_S == "Darwin" ]]; then
	cppstd=gnu23
	# Same as CMAKE_OSX_DEPLOYMENT_TARGET in CMakeLists.txt.
	extra_settings="-s os.version=14.0"
else
	cppstd=23
fi

for build_type in Debug Release; do
	conan install conanfile.txt \
		-b missing \
		-pr:b default \
		-of _d/cmake \
		-s build_type=${build_type} \
		-s compiler.cppstd=${cppstd} \
		${extra_settings}
done

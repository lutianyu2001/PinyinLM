#!/bin/bash
# Builds driver from driver.c against the librime installed under PREFIX (its include/rime_api.h and
# lib/librime.so, found at run time through an rpath), never against the system's librime: evaluations are run on
# the newest librime release, which is built from source (with librime-lua merged in) rather than taken from the
# distribution. EXTRA_RPATH adds directories the build needs at run time (its toolchain's libstdc++ and Lua).
# Writes driver.librime: PREFIX and the version the driver reports.
# usage: bash build_driver.sh PREFIX [EXTRA_RPATH]
set -e
here=$(cd "$(dirname "$0")" && pwd)
prefix=$(realpath "${1:?usage: build_driver.sh PREFIX [EXTRA_RPATH]}")
rpath=$prefix/lib${2:+:$2}
[ -f "$prefix/include/rime_api.h" ] && [ -e "$prefix/lib/librime.so" ] || { echo "no librime under $prefix" >&2; exit 1; }
gcc -O1 -o "$here/driver" "$here/driver.c" -I"$prefix/include" -L"$prefix/lib" -lrime -Wl,--disable-new-dtags,-rpath,"$rpath"
printf '%s\t%s\n' "$prefix" "$("$here/driver" --version)" > "$here/driver.librime"
cat "$here/driver.librime"

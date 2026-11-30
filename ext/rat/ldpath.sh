#!/bin/bash
# ldpath.sh PREFIX: the one directory to put on LD_LIBRARY_PATH for the extension (build.sh), printed on stdout.
#
# The extension runs inside the job's Python, so the LCG view cannot be sourced whole as run_rat.sh does: its
# PYTHONPATH and its numpy would shadow the job's (RAT_BUILD.md). Instead the libraries the extension resolves
# under the view's LD_LIBRARY_PATH (gcc 13's libstdc++, Boost, Armadillo, jsoncpp, rat-common, ...) are linked into
# PREFIX/python/libs, and only that directory goes on LD_LIBRARY_PATH. Not libratmlfmm: each module finds that of
# its own precision by its RPATH. Not the system's (/lib64, /usr/lib64): the loader finds those anyway.
set -o pipefail
P=$(cd "$1" && pwd)
D=$P/python/libs
rm -rf "$D"
mkdir -p "$D"
LDP=$(source "$P/env_rat.sh" > /dev/null 2>&1; printf %s "$LD_LIBRARY_PATH")
for so in "$P"/python/_rebco_rat_*.so; do
    LD_LIBRARY_PATH="$LDP" ldd "$so" | awk '/=> \// {print $1, $3}' | while read -r name path; do
        case "$path" in /lib64/* | /usr/lib64/* | /lib/* | /usr/lib/*) continue ;; esac
        case "$name" in libratmlfmm*) continue ;; esac
        [ -e "$D/$name" ] || ln -s "$(readlink -f "$path")" "$D/$name"
    done
    LD_LIBRARY_PATH="$LDP" ldd "$so" | grep "not found" >&2 && echo "ldpath.sh: $so has unresolved libraries" >&2
done
printf %s "$D"

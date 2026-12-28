#!/usr/bin/env bash
set -uo pipefail

# NOTE (S3-09): This wrapper only creates mktemp logs in /tmp; all GROMACS CLI output flags
# (-o, -s, -c, -p, -deffnm, -g, -e, -x, etc.) are forwarded verbatim to REAL_GMX.
# Callers must guard their working directories and child output paths before invoking gmx_safe.sh.
REAL_GMX="${REAL_GMX:-${GMX_BIN:-gmx}}"
NTOMP="${GMX_SAFE_NTOMP:-4}"
MAX_RETRIES="${GMX_SAFE_MAX_RETRIES:-12}"

# Avoid generating core dump files on transient GROMACS startup segfaults
ulimit -c 0 2>/dev/null || true

# Non-mdrun commands (editconf, pdb2gmx, grompp, trjconv, -version, etc.) pass straight through
if [[ $# -eq 0 || "$1" != "mdrun" ]]; then
    exec "${REAL_GMX}" "$@"
fi

shift
new_args=("mdrun")
has_ntmpi=0
has_ntomp=0
has_nb=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -pin)
            # Drop CG2AT2's hardcoded "-pin on" (conflicts with non-contiguous Slurm cgroups)
            shift
            if [[ $# -gt 0 ]]; then
                shift
            fi
            ;;
        -ntmpi)
            has_ntmpi=1
            new_args+=("$1")
            shift
            if [[ $# -gt 0 ]]; then
                new_args+=("$1")
                shift
            fi
            ;;
        -ntomp)
            has_ntomp=1
            new_args+=("$1")
            shift
            if [[ $# -gt 0 ]]; then
                new_args+=("$1")
                shift
            fi
            ;;
        -nb)
            has_nb=1
            new_args+=("$1")
            shift
            if [[ $# -gt 0 ]]; then
                new_args+=("$1")
                shift
            fi
            ;;
        *)
            new_args+=("$1")
            shift
            ;;
    esac
done

new_args+=("-pin" "off")
if [[ "${has_ntmpi}" -eq 0 ]]; then
    new_args+=("-ntmpi" "1")
fi
if [[ "${has_ntomp}" -eq 0 ]]; then
    new_args+=("-ntomp" "${NTOMP}")
fi
if [[ "${has_nb}" -eq 0 ]]; then
    new_args+=("-nb" "cpu")
fi

tmp_out=$(mktemp)
tmp_err=$(mktemp)
cleanup() {
    rm -f "${tmp_out}" "${tmp_err}"
}
trap cleanup EXIT

attempt=1
while [[ "${attempt}" -le "${MAX_RETRIES}" ]]; do
    : > "${tmp_out}"
    : > "${tmp_err}"

    # Run in a multi-statement subshell whose stderr goes to /dev/null:
    # 1) The trailing "exit $?" disables bash's single-command exec optimization,
    #    so the subshell exits normally with code 139 instead of dying by SIGSEGV,
    #    preventing the parent bash from printing "Segmentation fault".
    # 2) Any job-termination message printed by the subshell itself is discarded
    #    by 2>/dev/null, keeping CG2AT2's gromacs_outputs completely clean.
    (
        "${REAL_GMX}" "${new_args[@]}" >"${tmp_out}" 2>"${tmp_err}"
        exit $?
    ) 2>/dev/null
    rc=$?

    has_segfault=0
    if [[ "${rc}" -eq 139 || "${rc}" -eq 134 ]] || grep -qi "Segmentation fault" "${tmp_err}"; then
        has_segfault=1
    fi

    if [[ "${rc}" -eq 0 && "${has_segfault}" -eq 0 ]]; then
        cat "${tmp_out}"
        cat "${tmp_err}" >&2
        exit 0
    fi

    # Only retry on startup/runtime segfault or abort; real GROMACS physics/input errors fail fast
    if [[ "${has_segfault}" -eq 1 && "${attempt}" -lt "${MAX_RETRIES}" ]]; then
        attempt=$((attempt + 1))
        sleep 0.5
        continue
    fi

    cat "${tmp_out}"
    cat "${tmp_err}" >&2
    exit "${rc}"
done

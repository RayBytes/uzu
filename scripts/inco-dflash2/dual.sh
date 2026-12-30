#!/usr/bin/env bash
# One target and one proposal tree per verifier pass.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
primary=${INCO_DIR:-"$here/../../../inco-light"}
export UZU_TERMINAL_MODEL=${WEAVER_DIR:-"$HOME/models/Qwen4-35B-A3B-M-1208"}
unset UZU_TFM_SHAPE
prefix_checkpoint=0
spine=
cli=${INCO_CLI:-"$here/../../target/release/cli"}
unset UZU_C31_TREE
if [[ ${1:-} =~ ^--c(30|31)(-cache)?$ ]]; then
    spine=${DSPINE_DIR:-"$here/../../../spine30/q4"}
    if [[ $1 == *-cache ]]; then prefix_checkpoint=1; fi
    if [[ $1 == --c31* ]]; then
        case "${C31_ROUTE:-both}" in
            both|spine|inco) export UZU_C31_TREE=${C31_ROUTE:-both} ;;
            *) printf 'C31_ROUTE must be both, spine or inco.\n' >&2; exit 2 ;;
        esac
        # An older CLI silently ignores new environment variables.
        if [[ ! -x $cli ]] || ! LC_ALL=C grep -aFq 'UZU_C31_TREE' "$cli"; then
            printf 'C31 needs a rebuilt CLI. In uzu-fix run: cargo build --release --offline -p cli\n' >&2
            exit 1
        fi
    fi
    shift
    # Inco and DSpine2 use the same target taps. Do not load Weaver too.
    unset UZU_SPINE_WIDTH UZU_SPINE_BLEND UZU_SPINE_NOISE UZU_SPINE_DECAY UZU_SPINE_CAP
    unset UZU_SPINE_FLOOR UZU_SPINE_COST UZU_SPINE_LEARN UZU_SPINE_TEMP
    unset UZU_SPINE_COLS UZU_SPINE_K UZU_SPINE_BUDGET
    export UZU_SPINE_INCO=1
    set -- --c29 "$@"
elif [[ ${1:-} == --dspine2 || ${1:-} == --dspine2-cache ]]; then
    spine=${2:?expected the directory produced by scripts/dspine2/pack.py}
    if [[ $1 == --dspine2-cache ]]; then prefix_checkpoint=1; fi
    shift 2
    set -- --c29 "$@"
fi
if [[ ${1:-} == --c29-cache ]]; then
    prefix_checkpoint=1
    shift
    set -- --c29 "$@"
fi
if [[ ${1:-} =~ ^--c(22|23|24|25|27|27-pipe|28|29)$ ]]; then
    unset UZU_SMALL_SCORE UZU_QUICK_BURST
    unset UZU_LONG_HYBRID UZU_LATTICE_WEIGHTS UZU_SHARED_SPANS UZU_MOE_LOW_TILE
    unset UZU_PIPELINED_NGRAM UZU_LINEAR_HAZARDS UZU_EVENT_WAIT
    unset UZU_FUSED_GATED UZU_PAIR_COLUMNS UZU_INLINE_WRITE UZU_MOE_PAIRS
    unset UZU_MOE_PREFILL UZU_PACK_CAPTURE UZU_DRAFT_TAIL
    unset UZU_PREFILL_GATES UZU_PREFIX_CHECKPOINT
    if [[ $1 != --c22 ]]; then
        export UZU_LONG_HYBRID=1
    fi
    export UZU_WEAVER_CANDIDATES="$here/c21.f32"
    export UZU_ELASTIC_WEAVER=1 UZU_TERMINAL_ROWS=97920
    export UZU_WEAVER_FLOOR=0.12 UZU_WEAVER_FLOOR8=0.09
    if [[ $1 == --c27 || $1 == --c27-pipe || $1 == --c28 ]]; then
        if [[ $1 == --c28 ]]; then
            primary=${INCO_DIR:-"$here/../../../inco-parent28"}
        else
            primary=${INCO_DIR:-"$here/../../../inco-race26"}
        fi
        unset UZU_TRANSITION_WEIGHTS UZU_PARALLEL_INJECTION UZU_IDLE_BATCH
        unset UZU_BRANCH_FLOOR UZU_MOE_SINGLETON_DOT UZU_WIDE_LOOKUP UZU_EDIT_LOOKUP
        export UZU_LATTICE_WEIGHTS="$here/student26.f32" UZU_ACCEPT_BLEND=0.55
        export UZU_SMALL_SCORE=1 UZU_QUICK_BURST=1
    elif [[ $1 == --c24 ]]; then
        unset UZU_TRANSITION_WEIGHTS
        export UZU_LATTICE_WEIGHTS="$here/lattice24.f32" UZU_ACCEPT_BLEND=1
        export UZU_SHARED_SPANS=1
    else
        export UZU_TRANSITION_WEIGHTS="$here/c22.f32" UZU_ACCEPT_BLEND=0.55
    fi
    if [[ $1 == --c24 || $1 == --c25 || $1 == --c27-pipe || $1 == --c28 || $1 == --c29 ]]; then
        export UZU_MOE_LOW_TILE=1 UZU_PARALLEL_INJECTION=1
    fi
    if [[ $1 == --c25 || $1 == --c27-pipe || $1 == --c28 || $1 == --c29 ]]; then
        export UZU_PIPELINED_NGRAM=1 UZU_LINEAR_HAZARDS=1 UZU_EVENT_WAIT=1
    fi
    if [[ $1 == --c29 ]]; then
        unset UZU_IDLE_BATCH UZU_BRANCH_FLOOR UZU_MOE_SINGLETON_DOT
        export UZU_FUSED_GATED=1 UZU_PAIR_COLUMNS=1 UZU_INLINE_WRITE=1
        export UZU_MOE_PAIRS=1 UZU_MOE_PREFILL=1
        export UZU_PREFILL_GATES=1
        export UZU_WIDE_LOOKUP=1 UZU_EDIT_LOOKUP=adaptive
        export UZU_PACK_CAPTURE=1 UZU_DRAFT_TAIL=1
        if (( prefix_checkpoint )); then
            export UZU_PREFIX_CHECKPOINT=1
        fi
    fi
    shift
    export UZU_DRAFT_GUARD=1
    unset UZU_CANDIDATE_ONLY UZU_DEPTH_PROFILE
fi
if [[ -n $spine ]]; then
    if [[ ! -r $spine/config.json || ! -r $spine/model.safetensors ]]; then
        printf 'Expected a DSpine2 pack in %s (see scripts/dspine2/README.md).\n' "$spine" >&2
        exit 1
    fi
    unset UZU_TERMINAL_MODEL
    export UZU_DSPINE2="$spine" UZU_SPINE_VERIFY=1
elif [[ ! "$primary/model.safetensors" -ef "$UZU_TERMINAL_MODEL/model.safetensors" ]]; then
    printf 'INCO_DIR and WEAVER_DIR must share the same local target weights.\n' >&2
    exit 1
fi
exec "$cli" server --model "$primary" --host 127.0.0.1 "$@"

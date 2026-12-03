#!/bin/bash
set -euo pipefail

TEMP_JSON="temp/run_scan_temp.json"
SUMMARY_ONLY=false
START_SCAN=""
ONLY_SCAN=""
RESUME=false

usage() {
    cat <<EOF
Usage / 用法:
  $0 [options] <template_json> <output_base> [data_dir]

Options / 选项:
  --summary-only       only aggregate existing results / 只汇总已有结果
  --resume             skip scans with test_results.json / 跳过已完成 scan
  --start <scan_name>  start from a scan / 从指定 scan 开始
  --only <scan_name>   run only one scan / 只运行指定 scan
  -h, --help           show this help / 显示帮助

Default data_dir: data/PME/MVSFormerPP/DTU
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --summary-only)
            SUMMARY_ONLY=true
            shift
            ;;
        --resume)
            RESUME=true
            shift
            ;;
        --start)
            if [[ $# -lt 2 || "$2" == -* ]]; then
                echo "[error] --start requires a scan name / --start 需要 scan 名称" >&2
                usage >&2
                exit 2
            fi
            START_SCAN="$2"
            shift 2
            ;;
        --only)
            if [[ $# -lt 2 || "$2" == -* ]]; then
                echo "[error] --only requires a scan name / --only 需要 scan 名称" >&2
                usage >&2
                exit 2
            fi
            ONLY_SCAN="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "[error] unknown option: $1 / 未知选项：$1" >&2
            usage >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi

TEMPLATE="$1"
OUTPUT_BASE="$2"
DATA_DIR="${3:-data/PME/MVSFormerPP/DTU}"

if [[ ! -f "$TEMPLATE" ]]; then
    echo "[error] template not found: $TEMPLATE / 模板不存在：$TEMPLATE" >&2
    exit 1
fi
if [[ -n "$START_SCAN" && -n "$ONLY_SCAN" ]]; then
    echo "[error] --start and --only cannot be used together / --start 与 --only 不能同时使用" >&2
    exit 2
fi

shopt -s nullglob
scan_dirs=("$DATA_DIR"/*/)
scans=()
for d in "${scan_dirs[@]}"; do
    scans+=("$(basename "$d")")
done
if [[ ${#scans[@]} -eq 0 ]]; then
    echo "[error] no scan directories found under $DATA_DIR / 在 $DATA_DIR 下未找到扫描目录" >&2
    exit 1
fi
mapfile -t scans < <(printf '%s\n' "${scans[@]}" | sort -V)
total=${#scans[@]}

scan_exists() {
    local s
    for s in "${scans[@]}"; do
        [[ "$s" == "$1" ]] && return 0
    done
    return 1
}

if [[ -n "$START_SCAN" ]] && ! scan_exists "$START_SCAN"; then
    echo "[error] scan not found for --start: $START_SCAN / --start 未找到 scan：$START_SCAN" >&2
    exit 2
fi
if [[ -n "$ONLY_SCAN" ]] && ! scan_exists "$ONLY_SCAN"; then
    echo "[error] scan not found for --only: $ONLY_SCAN / --only 未找到 scan：$ONLY_SCAN" >&2
    exit 2
fi

mkdir -p "$(dirname "$TEMP_JSON")"

scan_is_complete() {
    local out_base="$1" scan="$2" scan_out latest
    scan_out="$out_base/$scan"
    if [ ! -d "$scan_out" ]; then
        return 1
    fi
    latest=$(find "$scan_out" -mindepth 1 -maxdepth 1 -type d -name '20*' -printf '%f\n' | sort | tail -1)
    if [ -z "$latest" ] || [ ! -f "$scan_out/$latest/test_results.json" ]; then
        return 1
    fi
    return 0
}

all_scans_complete() {
    local scan
    for scan in "${scans[@]}"; do
        scan_is_complete "$OUTPUT_BASE" "$scan" || return 1
    done
    return 0
}

if $RESUME && ! $SUMMARY_ONLY && [[ -z "$START_SCAN" ]] && [[ -z "$ONLY_SCAN" ]]; then
    if all_scans_complete; then
        SUMMARY_ONLY=true
        echo "  [Resume] all scans already complete, skip running (summary only). / [续跑] 所有 scan 已完成，仅汇总。"
    else
        echo "  [Resume] skip completed scans individually. / [续跑] 跳过已完成的 scan。"
    fi
fi

echo "============================================"
echo "  PME Batch Eval"
echo "  Template:    $TEMPLATE"
echo "  Output base: $OUTPUT_BASE"
echo "  Data dir:    $DATA_DIR"
echo "  Total scans: $total"
if $SUMMARY_ONLY; then
    echo "  Mode: summary-only"
fi
if [ -n "$START_SCAN" ]; then
    echo "  Start from:  $START_SCAN"
fi
if [ -n "$ONLY_SCAN" ]; then
    echo "  Only scan:   $ONLY_SCAN"
fi
echo "============================================"

if ! $SUMMARY_ONLY; then
    i=0
    ran=0
    skipped=0
    started=false
    if [ -z "$START_SCAN" ]; then
        started=true
    fi
    for scan in "${scans[@]}"; do
        i=$((i + 1))
        if ! $started; then
            if [ "$scan" = "$START_SCAN" ]; then
                started=true
            else
                echo "[$i/$total] Skipping $scan (start from $START_SCAN)"
                skipped=$((skipped + 1))
                continue
            fi
        fi
        if [ -n "$ONLY_SCAN" ] && [ "$scan" != "$ONLY_SCAN" ]; then
            echo "[$i/$total] Skipping $scan (only $ONLY_SCAN)"
            skipped=$((skipped + 1))
            continue
        fi
        if $RESUME && scan_is_complete "$OUTPUT_BASE" "$scan"; then
            echo "[$i/$total] Skipping $scan (already complete)"
            skipped=$((skipped + 1))
            continue
        fi
        dataPath="$DATA_DIR/$scan"
        outputPath="$OUTPUT_BASE/$scan"

        echo ""
        echo "[$i/$total] Running $scan ..."
        echo "  dataPath:   $dataPath"
        echo "  outputPath: $outputPath"

        python -c "
import json
with open('$TEMPLATE') as f:
    cfg = json.load(f)
cfg['data_path'] = '$dataPath'
cfg['output_path'] = '$outputPath'
cfg['checkpoint'] = ''
with open('$TEMP_JSON', 'w') as f:
    json.dump(cfg, f, indent=4)
"

        if ! python eval.py "$TEMP_JSON"; then
            echo "[error] eval failed: $scan; temp JSON kept at $TEMP_JSON / 评测失败：$scan；临时 JSON 保留在 $TEMP_JSON" >&2
            exit 1
        fi
        rm -f "$TEMP_JSON"
        ran=$((ran + 1))

        echo "[$i/$total] $scan done."
    done

    echo ""
    echo "============================================"
    echo "  Batch finished: ran $ran, skipped $skipped, total $total. / 批量结束：执行 $ran 个，跳过 $skipped 个，共 $total 个。"
    echo "============================================"
fi

if [[ ! -d "$OUTPUT_BASE" ]]; then
    echo "[error] output directory not found: $OUTPUT_BASE / 输出目录不存在：$OUTPUT_BASE" >&2
    exit 1
fi

SUMMARY_JSON="$OUTPUT_BASE/all_scans_render_summary.json"
echo ""
echo "Aggregating summary to $SUMMARY_JSON ..."

python -c "
import json, os

output_base = '$OUTPUT_BASE'

all_summaries = {}
for scan in sorted(os.listdir(output_base)):
    scan_dir = os.path.join(output_base, scan)
    if not os.path.isdir(scan_dir):
        continue
    timestamps = sorted([d for d in os.listdir(scan_dir) if os.path.isdir(os.path.join(scan_dir, d))])
    if not timestamps:
        print(f'  [WARN] no timestamp dir in {scan_dir}, skipping {scan}')
        continue
    latest_ts = timestamps[-1]
    results_path = os.path.join(scan_dir, latest_ts, 'test_results.json')
    if not os.path.exists(results_path):
        print(f'  [WARN] {results_path} not found, skipping {scan}')
        continue
    with open(results_path) as f:
        data = json.load(f)
    all_summaries[scan] = data['summary']
    print(f'  [OK] {scan}  ({latest_ts})')

with open('$SUMMARY_JSON', 'w') as f:
    json.dump(all_summaries, f, indent=4)

print(f'')
print(f'Summary saved to $SUMMARY_JSON ({len(all_summaries)} scans)')
"

EFFICIENCY_JSON="$OUTPUT_BASE/all_scans_efficiency.json"
echo ""
echo "Aggregating efficiency to $EFFICIENCY_JSON ..."

python -c "
import json, os

output_base = '$OUTPUT_BASE'

all_efficiency = {}
for scan in sorted(os.listdir(output_base)):
    scan_dir = os.path.join(output_base, scan)
    if not os.path.isdir(scan_dir):
        continue
    timestamps = sorted([d for d in os.listdir(scan_dir) if os.path.isdir(os.path.join(scan_dir, d))])
    if not timestamps:
        print(f'  [WARN] no timestamp dir in {scan_dir}, skipping {scan}')
        continue
    latest_ts = timestamps[-1]
    efficiency_path = os.path.join(scan_dir, latest_ts, 'training_efficiency.json')
    if not os.path.exists(efficiency_path):
        print(f'  [WARN] {efficiency_path} not found, skipping {scan}')
        continue
    with open(efficiency_path) as f:
        data = json.load(f)
    all_efficiency[scan] = data
    print(f'  [OK] {scan}  ({latest_ts})  '
          f'time={data.get(\"train_time_s\", data.get(\"training_time_seconds\", 0)):.1f}s  '
          f'max={data.get(\"peak_mem_mb\", data.get(\"gpu_memory_max_mb\", 0)):.0f}MB@e{data.get(\"gpu_memory_max_epoch\", \"?\")}  '
          f'min={data.get(\"gpu_memory_min_mb\", 0):.0f}MB@e{data.get(\"gpu_memory_min_epoch\", \"?\")}  '
          f'last={data.get(\"gpu_memory_last_mb\", 0):.0f}MB@e{data.get(\"gpu_memory_last_epoch\", \"?\")}')

with open('$EFFICIENCY_JSON', 'w') as f:
    json.dump(all_efficiency, f, indent=4)

print(f'')
print(f'Efficiency saved to $EFFICIENCY_JSON ({len(all_efficiency)} scans)')
"
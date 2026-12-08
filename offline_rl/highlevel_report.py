"""Build an evidence-only Chinese report from a high-level learning run.

Usage: python -m offline_rl.highlevel_report --run-dir RUN_DIRECTORY
The input artifacts are never changed. Missing and failed experiments remain
visible; this script never trains, selects checkpoints, or fills missing data.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np


METHODS = ('iql', 'bc', 'balanced', 'random')
LABELS = {'iql': 'IQL + A*', 'bc': 'BC + A*',
          'balanced': 'Balanced + A*', 'random': 'Random + A*'}
COLORS = {'iql': '#17b5a5', 'bc': '#4b87d1', 'balanced': '#f2ae4c', 'random': '#a9a8bd'}


def escape(value):
    return html.escape(str(value), quote=True)


def number(value, digits=2):
    if value is None:
        return '—'
    try:
        return f'{float(value):.{digits}f}' if np.isfinite(float(value)) else '—'
    except (TypeError, ValueError):
        return escape(value)


def load_json(path, warnings, required=True):
    path = Path(path)
    if not path.is_file():
        if required:
            warnings.append(f'缺少文件：{path.name}')
        return {}
    try:
        result = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(result, dict):
            raise ValueError('JSON 顶层必须是对象')
        return result
    except (ValueError, OSError) as exc:
        warnings.append(f'无法读取 {path.name}：{exc}')
        return {}


def load_jsonl(path, warnings):
    if not path.is_file():
        warnings.append(f'缺少训练日志：{path.name}')
        return []
    records = []
    for index, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError('记录必须是对象')
            records.append(record)
        except ValueError as exc:
            warnings.append(f'{path.name} 第 {index} 行尚未写完整或无效：{exc}')
    return records


def finite_mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def _plot_field(ax, records, field, title, percent=False):
    found = False
    for split, color, linestyle in (('train', '#17a99c', '-'), ('validation', '#546dc7', '--')):
        points = [(r.get('update'), r.get(split, {}).get(field)) for r in records]
        points = [(float(x), float(y)) for x, y in points if x is not None and y is not None
                  and np.isfinite(float(x)) and np.isfinite(float(y))]
        if points:
            found = True
            x, y = np.asarray(points).T
            ax.plot(x, y * (100 if percent else 1), color=color, linestyle=linestyle,
                    linewidth=2, marker='o', markersize=3, label=split)
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold')
    ax.set_xlabel('Gradient updates')
    ax.grid(alpha=.18)
    if percent:
        ax.set_ylabel('Behavior-action agreement (%)')
        ax.set_ylim(0, 100)
    else:
        ax.set_ylabel('Diagnostic loss')
    if found:
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(.5, .5, 'No recorded data', transform=ax.transAxes, ha='center', color='#9b3434')


def training_figure(logs, output):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), constrained_layout=True)
    for ax, method, field, title, percent in (
        (axes[0, 0], 'bc', 'action_accuracy', 'BC: action agreement', True),
        (axes[0, 1], 'iql', 'action_accuracy', 'IQL: action agreement', True),
        (axes[0, 2], 'bc', 'actor_loss', 'BC: actor loss', False),
        (axes[1, 0], 'iql', 'q_loss', 'IQL: twin-Q Bellman loss', False),
        (axes[1, 1], 'iql', 'value_loss', 'IQL: expectile value loss', False),
        (axes[1, 2], 'iql', 'actor_loss', 'IQL: weighted actor loss', False)):
        _plot_field(ax, logs[method], field, title, percent)
    fig.suptitle('Offline fitting diagnostics | not closed-loop task success', fontsize=15, fontweight='bold')
    fig.savefig(output / 'training_diagnostics.png', dpi=160, facecolor='white')
    plt.close(fig)


def success_figure(stats, total, output):
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    x = np.arange(len(METHODS))
    for offset, key, label, color in ((-.18, 'goal', 'Goal reached', '#7e9cc8'),
                                     (.18, 'success', 'Goal + free coverage >=95%', '#17ad9f')):
        heights = [stats[m][key] for m in METHODS]
        bars = ax.bar(x + offset, heights, .34, color=color, label=label)
        for bar, value in zip(bars, heights):
            ax.text(bar.get_x()+bar.get_width()/2, value+.15,
                    f'{value}/{total}' if total is not None else f'{value}/?',
                    ha='center', fontsize=10)
    ax.set_xticks(x, [LABELS[m] + f"\ncompleted: {stats[m]['completed']}" for m in METHODS])
    ax.set_ylim(0, max([total or 0] + [s['completed'] for s in stats.values()] + [1]) * 1.25)
    ax.set_ylabel('Number of test maps')
    ax.set_title('Held-out closed-loop outcomes (missing runs are not successes)', loc='left', fontweight='bold')
    ax.legend(frameon=False, loc='upper left')
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    fig.savefig(output / 'success_counts.png', dpi=160, facecolor='white')
    plt.close(fig)


def path_figure(pairs, output):
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    for index, method in enumerate(('iql', 'bc', 'random')):
        records = pairs[method]
        values = np.asarray([r['ratio'] for r in records])
        if len(values):
            # Deterministic offsets, not random jitter or selected examples.
            offsets = np.linspace(-.12, .12, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(index+offsets, values, color=COLORS[method], s=40, alpha=.8)
            ax.plot([index-.2, index+.2], [values.mean()]*2, color='#152e43', linewidth=3)
            ax.text(index, .98, f'n={len(values)}\nmean={values.mean():.3f}',
                    transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=10)
        else:
            ax.text(index, .5, 'No matched successes', transform=ax.get_xaxis_transform(),
                    ha='center', fontsize=9, color='#a84444')
    ax.axhline(1., color='#c75b4b', linestyle='--', linewidth=1.3, label='Balanced reference = 1')
    ax.set_xticks(range(3), [LABELS[m] for m in ('iql', 'bc', 'random')])
    ax.set_xlim(-.5, 2.5)
    ax.set_ylabel('Path length / balanced path length')
    ax.set_title('Paired paths: both methods must reach goal with >=95% free coverage',
                 loc='left', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, loc='lower right')
    fig.savefig(output / 'paired_path_ratios.png', dpi=160, facecolor='white')
    plt.close(fig)


def example_seed(manifest, warnings):
    declared = manifest.get('seeds', {}).get('test', [])
    sizes = manifest.get('map_sizes', {}).get('test', {})
    candidates = [int(seed) for seed in declared if str(seed) in sizes and int(sizes[str(seed)]) == 80]
    if not candidates:
        warnings.append('缺少预声明的 80×80 测试地图清单；不以已完成结果代替固定案例抽取。')
        return None
    return min(candidates)


def trajectory_figure(run_dir, seed, episodes, output, warnings):
    fig, axes = plt.subplots(2, 2, figsize=(11, 11), constrained_layout=True)
    cmap = ListedColormap(['#142331', '#cbd5d9', '#3b4850'])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5], cmap.N)
    for ax, method in zip(axes.flat, METHODS):
        ax.set_title(LABELS[method], loc='left', fontweight='bold')
        path = run_dir / 'evaluation' / 'episodes' / f'test_80_{seed}_{method}.trajectory.npz'
        if seed is None or not path.is_file():
            ax.text(.5, .5, 'Trajectory unavailable', ha='center', transform=ax.transAxes, color='#a84444')
            ax.set_axis_off()
            if seed is not None:
                warnings.append(f'固定案例缺少轨迹：{path.name}')
            continue
        try:
            with np.load(path, allow_pickle=False) as saved:
                grid = np.asarray(saved['final_belief'])
                positions = np.asarray(saved['positions'])
                start, goal = np.asarray(saved['start']), np.asarray(saved['goal'])
            if grid.shape != (80, 80) or positions.ndim != 2 or positions.shape[1] != 2:
                raise ValueError('轨迹或地图形状无效')
            if not np.isin(grid, [-1, 0, 1]).all() or not np.isfinite(positions).all():
                raise ValueError('轨迹必须有限，地图必须是 -1/0/1 观测网格')
            ax.imshow(grid+1, origin='lower', cmap=cmap, norm=norm, interpolation='nearest')
            ax.plot(positions[:, 0], positions[:, 1], color=COLORS[method], lw=1.25, alpha=.95)
            ax.scatter(*start, color='#2563c0', s=55, marker='o', edgecolor='white', zorder=4, label='Start')
            ax.scatter(*goal, color='#d33a47', s=95, marker='*', edgecolor='white', zorder=4, label='Goal')
            ax.scatter(*positions[-1], color=COLORS[method], s=40, marker='s', edgecolor='#152e43', zorder=5, label='Final')
            row = next((r for r in episodes if r.get('seed') == seed and r.get('size') == 80
                        and r.get('behavior') == method), {})
            coverage = row.get('reachable_free_coverage')
            detail = (f"{row.get('status', 'status unavailable')} | "
                      f"Cfree={number(100*coverage if coverage is not None else None, 1)}% | "
                      f"L={number(row.get('path_length'), 1)}")
            ax.set_xlabel(detail, fontsize=9)
            ax.set_xlim(-.5, 79.5)
            ax.set_ylim(-.5, 79.5)
            ax.set_aspect('equal')
            ax.legend(loc='upper right', fontsize=8, framealpha=.88)
        except (ValueError, KeyError, OSError) as exc:
            warnings.append(f'无法显示 {path.name}：{exc}')
            ax.text(.5, .5, 'Invalid trajectory artifact', transform=ax.transAxes, ha='center')
    fig.suptitle(f'Fixed example: smallest declared 80x80 test seed = {seed}\n'
                 'Observed final beliefs only | dark = unknown, light = free, grey = wall',
                 fontsize=13, fontweight='bold')
    fig.savefig(output / 'fixed_example_trajectories.png', dpi=160, facecolor='white')
    plt.close(fig)


def table(headers, rows, class_name=''):
    return ('<div class="table-scroll"><table class="'+escape(class_name)+'"><thead><tr>' +
            ''.join('<th>'+escape(h)+'</th>' for h in headers) + '</tr></thead><tbody>' +
            ''.join('<tr>'+''.join('<td>'+str(cell)+'</td>' for cell in row)+'</tr>' for row in rows) +
            '</tbody></table></div>')


def build_report(run_dir):
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f'Run directory does not exist: {run_dir}')
    output = run_dir / 'report'
    output.mkdir(parents=True, exist_ok=True)
    warnings = []
    training = load_json(run_dir/'models'/'training_summary.json', warnings)
    evaluation = load_json(run_dir/'evaluation'/'evaluation.json', warnings)
    audit = load_json(run_dir/'models'/'dataset_audit.json', warnings, required=False)
    manifest = load_json(run_dir/'data'/'manifest.json', warnings, required=False)
    config = training.get('config', {})
    if not manifest and config.get('manifest'):
        manifest = load_json(Path(config['manifest']), warnings, required=False)
    logs = {m: load_jsonl(run_dir/'models'/f'{m}_training.jsonl', warnings) for m in ('bc', 'iql')}
    protocol = evaluation.get('protocol') or manifest.get('protocol', {})
    seeds = evaluation.get('seeds') or manifest.get('seeds', {}).get('test', [])
    total = len(set(seeds)) if seeds else None
    if evaluation.get('split') != 'test':
        warnings.append('评测文件缺失或 split 不是 test；不能作为完整留出测试结论。')
    if not total:
        warnings.append('没有可核对的预声明测试 seed 清单。')
    if set(evaluation.get('methods', [])) != set(METHODS):
        warnings.append('评测协议尚未包含 IQL、BC、balanced、random 四个方法。')
    if set(training.get('methods', {})) != {'bc', 'iql'}:
        warnings.append('两种模型的训练汇总尚未齐全。')
    episodes = evaluation.get('episodes', [])
    keys = [(r.get('size'), r.get('seed'), r.get('behavior')) for r in episodes]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        warnings.append(f'发现重复评测记录：{duplicates}；以下指标保留第一条，不能视为完整报告。')
    unique = {}
    for key, row in zip(keys, episodes):
        unique.setdefault(key, row)
    episodes = list(unique.values())
    errors = [('数据采集', row) for row in manifest.get('errors', [])]
    errors += [('模型数据审计', row) for row in audit.get('collection_errors', [])]
    errors += [('闭环评测', row) for row in evaluation.get('errors', [])]
    if errors:
        warnings.append(f'来源文件记录了 {len(errors)} 条异常；任务尚未完整。')
    stats, pairs = {}, {}
    for method in METHODS:
        rows = [r for r in episodes if r.get('behavior') == method and r.get('seed') in seeds]
        stats[method] = dict(completed=len(rows), goal=sum(bool(r.get('goal_reached')) for r in rows),
            success=sum(bool(r.get('task_success_95')) for r in rows),
            success99=sum(bool(r.get('task_success_99')) for r in rows),
            coverage=finite_mean(r.get('reachable_free_coverage') for r in rows),
            success_path=finite_mean(r.get('path_length') for r in rows if r.get('task_success_95')),
            steps=finite_mean(r.get('steps') for r in rows),
            seconds=finite_mean(r.get('seconds') for r in rows),
            statuses=Counter(str(r.get('status', 'missing')) for r in rows))
        if total is not None and stats[method]['completed'] != total:
            warnings.append(f"{LABELS[method]} 仅完成 {stats[method]['completed']}/{total} 张测试地图。")
    baseline = {(r['size'], r['seed']): r for r in episodes if r.get('behavior') == 'balanced'
                and r.get('seed') in seeds and r.get('task_success_95') and r.get('path_length', 0) > 0}
    for method in ('iql', 'bc', 'random'):
        pairs[method] = []
        for row in episodes:
            key = (row.get('size'), row.get('seed'))
            if row.get('behavior') == method and row.get('task_success_95') and key in baseline:
                pairs[method].append(dict(size=key[0], seed=key[1],
                    ratio=float(row['path_length'])/baseline[key]['path_length'],
                    path=float(row['path_length']), baseline_path=float(baseline[key]['path_length'])))
        pairs[method].sort(key=lambda r: (r['size'], r['seed']))
    seed = example_seed(manifest, warnings)
    with plt.rc_context({'font.family':'DejaVu Sans', 'axes.spines.top':False,
                         'axes.spines.right':False, 'font.size':10}):
        training_figure(logs, output)
        success_figure(stats, total, output)
        path_figure(pairs, output)
        trajectory_figure(run_dir, seed, episodes, output, warnings)
    warnings = list(dict.fromkeys(warnings))
    complete = not warnings
    summary_rows = []
    for method in METHODS:
        s = stats[method]
        suffix = str(total) if total is not None else '?'
        summary_rows.append([escape(LABELS[method]), f"{s['completed']}/{suffix}",
            f"{s['goal']}/{suffix}", f"{s['success']}/{suffix}", f"{s['success99']}/{suffix}",
            number(100*s['coverage'] if s['coverage'] is not None else None)+'%',
            number(s['success_path']), number(s['steps'], 1), number(s['seconds'], 1)])
    paired_rows = []
    for method, rows in pairs.items():
        pooled = sum(r['path'] for r in rows)/sum(r['baseline_path'] for r in rows) if rows else None
        paired_rows.append([escape(LABELS[method]), len(rows),
            number(finite_mean(r['ratio'] for r in rows), 3), number(pooled, 3),
            '、'.join(f"{r['size']}×{r['size']} / {r['seed']}" for r in rows) or '无共同成功地图'])
    failures = [r for r in episodes if not r.get('task_success_95')]
    failure_rows = [[escape(LABELS.get(r.get('behavior'), r.get('behavior'))), r.get('size', '—'),
        r.get('seed', '—'), escape(r.get('status', 'missing')),
        number(100*r['reachable_free_coverage'] if r.get('reachable_free_coverage') is not None else None)+'%',
        number(r.get('goal_distance')), r.get('steps', '—')] for r in failures]
    all_rows = [[escape(LABELS.get(r.get('behavior'), r.get('behavior'))), r.get('size', '—'),
        r.get('seed', '—'), escape(r.get('status', 'missing')),
        '是' if r.get('task_success_95') else '<span class="bad">否</span>',
        number(100*r['reachable_free_coverage'] if r.get('reachable_free_coverage') is not None else None)+'%',
        number(r.get('path_length')), r.get('steps', '—'), number(r.get('seconds'), 1)]
        for r in sorted(episodes, key=lambda r:(r.get('size', 0),r.get('seed', 0),r.get('behavior', '')))]
    method_rows = []
    for method in ('bc', 'iql'):
        method_info = training.get('methods', {}).get(method, {})
        method_rows.append([LABELS[method], method_info.get('updates', '未完成'),
            number(method_info.get('seconds'), 1), escape(method_info.get('sha256', '缺失'))])
    map_counts = training.get('map_counts', audit.get('map_counts', {}))
    declared_counts = {k:len(v) for k,v in manifest.get('seeds', {}).items()}
    feature = training.get('feature_spec', manifest.get('feature_spec', {}))
    parameter_rows = [
        ['训练地图 / 验证地图 / 测试地图（预声明）',
         ' / '.join(str(declared_counts.get(k, '未知')) for k in ('train','validation','test')),
         '按地图 seed 隔离；测试只用于最后闭环评测'],
        ['实际载入训练地图 / 验证地图',
         f"{map_counts.get('train','未知')} / {map_counts.get('validation','未知')}", '读取训练数据审计'],
        ['高层决策条数（train / validation）',
         ' / '.join(str(training.get('split_counts', {}).get(k, '未知')) for k in ('train','validation')),
         '每条是一个观测位置选项，不是一帧移动'],
        ['隐层宽度 H / batch B / 每方法更新次数',
         f"{config.get('hidden_dim','未知')} / {config.get('batch_size','未知')} / {config.get('updates','未知')}",
         '本轮预定 H=64、B=64、4000 次；表中数值来自真实 config，均属工程预设'],
        ['激光射线 / 范围', f"{protocol.get('sensor_rays','未知')} / {protocol.get('sensor_range','未知')} 格",
         '预定 32 / 12；按真实协议列值，工程预设'],
        ['候选上限 / context 维度 / candidate 维度',
         f"{feature.get('max_candidates','未知')} / {feature.get('context_dim','未知')} / {feature.get('candidate_dim','未知')}",
         '仅输入观测地图及因果历史特征'],
        ['学习率 / γ / expectile / temperature',
         ' / '.join(str(config.get(k,'未知')) for k in ('learning_rate','discount','expectile','temperature')),
         'IQL 定义来自原论文；这些具体数值没有在本任务上做敏感性验证'],
        ['奖励缩放 / target τ', f"{config.get('reward_scale','未知')} / {config.get('target_tau','未知')}",
         '固定训练设置；不使用测试结果选择'],
        ['步数预算 / 到达容差',f"{protocol.get('max_steps','未知')} / {protocol.get('goal_tolerance','未知')}",
         '共享 A* 控制与最终目标判定'],
        ['完整探索 / 残留过滤 / 额外扫描',
         f"{protocol.get('complete_coverage','未知')} / {protocol.get('residual_cell_limit','未知')} / {protocol.get('detail_scan','未知')}",
         '四方法共享控制与感知协议'],
        ['训练随机种子 / checkpoint 选择',str(config.get('seed','未知'))+' / '+str(config.get('checkpoint_selection','未知')),
         '固定预算最终模型；不能依据测试图表现回头调参'],
    ]
    error_html = table(['阶段','错误记录'], [[escape(stage),'<code>'+escape(json.dumps(row,ensure_ascii=False))+'</code>']
                                           for stage,row in errors]) if errors else '<p>来源文件未记录执行异常。</p>'
    warning_html = ('<ul>'+''.join('<li>'+escape(item)+'</li>' for item in warnings)+'</ul>') if warnings else '<p>计划中的四方法测试均有记录，训练模型与案例文件齐全。</p>'
    missing_html = []
    completed_keys = {(r.get('seed'),r.get('behavior')) for r in episodes}
    for method in METHODS:
        missing = [seed for seed in seeds if (seed,method) not in completed_keys]
        if missing:
            missing_html.append(f'<p><strong>{escape(LABELS[method])}</strong> 未完成 seeds：{escape(missing)}</p>')
    provenance = dict(manifest_sha256=training.get('manifest_sha256'),
        evaluation_manifest_sha256=evaluation.get('manifest_sha256'),
        checkpoint_sha256=evaluation.get('checkpoint_sha256', {}),
        collection_source_sha256=manifest.get('source_sha256', {}),
        training_source_sha256=config.get('source_sha256', {}))
    css = '''body{margin:0;background:#edf2f5;color:#173044;font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1200px;margin:36px auto;padding:0 28px}header{padding:38px 42px;color:white;background:linear-gradient(120deg,#102c40,#19656c);border-radius:18px}
h1{font-size:32px;line-height:1.3;margin:8px 0 14px}h2{font-size:22px;margin-top:0}h3{font-size:17px}p{margin:12px 0}.eyebrow{color:#9ae1db;letter-spacing:2px;font-weight:600}
section{background:white;padding:28px 32px;margin-top:22px;border-radius:14px;box-shadow:0 4px 18px #17304408}.warning{border-left:6px solid #d38b2a}.good{border-left:6px solid #17a99c}.badge{display:inline-block;background:#ffffff22;padding:5px 13px;border-radius:30px}
figure{margin:20px 0}img{max-width:100%;display:block;margin:auto}figcaption{font-size:13px;color:#607686;margin-top:10px}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:12px 10px;border-bottom:1px solid #e2eaee;text-align:left;vertical-align:top}th{background:#edf4f6;white-space:nowrap}td code,pre{overflow-wrap:anywhere;word-break:break-all}pre{white-space:pre-wrap;background:#f1f5f7;padding:18px;font-size:12px}.bad{color:#b34242;font-weight:700}.muted{color:#607686}a{color:#087e79}details{margin-top:18px}summary{cursor:pointer;font-weight:600}footer{padding:22px;color:#657d8b;font-size:12px}@media print{body{background:white}main{margin:0;padding:0}section{break-inside:avoid;box-shadow:none}details{display:block}}'''
    report = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>分层离线探索：训练与闭环验证</title><style>{css}</style></head><body><main>
<header><div class="eyebrow">OFFLINE LEARNING · VIEWPOINT DECISIONS</div><h1>分层离线探索：训练与闭环验证</h1><p>学习策略选择观测位置，A* 负责已知自由空间中的安全移动。</p><span class="badge">{'记录完整' if complete else '实验未完整 / 结果待核查'}</span><p class="muted" style="color:#d0e7ea">生成时间：{escape(datetime.now(timezone.utc).isoformat(timespec='seconds'))} · 本报告只读取已有实验文件。</p></header>
<section class="{'good' if complete else 'warning'}"><h2>数据完整性</h2>{warning_html}{''.join(missing_html)}<p>“记录完整”只表示本轮计划均有结果，不表示方法有效或优于基线。所有失败、超时及执行错误保留在下表。</p></section>
<section><h2>方法与归因范围</h2><p>IQL / BC 网络为一组安全观测候选打分，选择一个离散观测位置。候选生成、碰撞检测、A* 路径执行、在线探索完成审计、最终终点导航由四种方法共享。balanced 是固定综合评分，random 在同一候选集合内随机选择；BC 是行为克隆对照，不称为强化学习。</p><p>高层转移采用实际持续步数的半马尔可夫奖励与折扣。网络不直接输出每帧位移。成功说明“学习选点 + 工程控制器”整体可以完成任务，不能归因于神经网络独立学会路径规划、避障或终止判断。</p><p>机器人决策仅使用局部感知形成的观测地图。真实地图只在运行结束后用于计算可达自由区域覆盖率，报告轨迹图仅展示 final_belief。</p></section>
<section><h2>闭环验证结果</h2><p>严格任务成功定义：到达目标，且可达自由区域覆盖率 Cfree ≥ 95%。Cfree 的分母为从起点可达的真实自由栅格；它是事后评测指标，不输入策略。到达目标单独成功、95% 与 99% 完整任务同时列出。</p>{table(['方法','完成/计划','到达目标','目标且≥95%','目标且≥99%','平均 Cfree','成功平均路径','平均步数','平均秒数'],summary_rows)}<p class="muted">平均 Cfree / 步数 / 秒数基于所有已完成的记录，包含失败；平均路径仅基于任务成功记录，不能直接用于不同成功率方法间的效率结论。秒数包含感知、规划和记录开销，不是训练耗时。</p><figure><img src="success_counts.png" alt="四方法成功数"><figcaption>分母始终为预声明测试地图数，未完成测试不会计为成功。</figcaption></figure></section>
<section><h2>路径效率：只比较双方成功的同一地图</h2>{table(['方法相对 balanced','共同成功地图数','逐图比值均值','总路径比值','配对地图（尺寸 / seed）'],paired_rows)}<p>比值 = 本方法实际路径长度 / balanced 实际路径长度。小于 1 表示该配对条件下更短，大于 1 表示更长。这不是“实际 / 理论最优”比值。失败或超时的短轨迹全部排除；各方法成功子集不同，不能忽略成功率来排名。</p><figure><img src="paired_path_ratios.png" alt="双方成功地图上的路径长度比"><figcaption>每点是一张配对测试地图，深色横线是逐图比值均值；没有配对成功时不计算比值。</figcaption></figure></section>
<section><h2>固定案例：80×80，seed {escape(seed if seed is not None else '未能确定')}</h2><p>选择规则提前固定为预声明 80×80 测试地图中 seed 最小者，禁止按成功与否或图形美观筛选。四幅图使用各方法自己的最终观测地图，暗色未知区不会被真实地图补全。</p><figure><img src="fixed_example_trajectories.png" alt="固定测试地图四方法轨迹"><figcaption>圆点为起点，红星为目标，方块为最终位置；失败案例照常展示。</figcaption></figure></section>
<section><h2>训练与验证诊断</h2>{table(['方法','实际更新次数','训练秒数','最终 checkpoint SHA256'],method_rows)}<p>action_accuracy 衡量网络与离线行为动作的一致率，不是探索成功率。训练/验证 loss 用于检查拟合过程，不作为测试地图上的性能替代。所有模型按固定更新预算保留最终 checkpoint。</p><figure><img src="training_diagnostics.png" alt="训练与验证诊断曲线"><figcaption>仅绘制真实 JSONL 中存在的字段；缺失曲线明确标注无记录，不插值伪造训练结果。</figcaption></figure></section>
<section><h2>参数、数据与控制协议</h2>{table(['设置','实际记录','依据 / 说明'],parameter_rows)}<p>IQL 的 expectile 价值回归、Q 更新和优势加权策略提取有方法文献依据：<a href="https://arxiv.org/abs/2110.06169">Kostrikov, Nair &amp; Levine, Offline Reinforcement Learning with Implicit Q-Learning</a>；实现对照可查<a href="https://github.com/ikostrikov/implicit_q_learning">作者官方代码</a>。本任务的候选特征、H=64、B=64、4000 次更新、32 射线、12 格范围与奖励缩放属于工程预设，没有宣称论文证明这些具体设置最优。</p><p>本轮使用一个训练随机种子，留出地图数量有限。测试集只能评测，不能根据本报告反复选权重、阈值或 checkpoint；后续调参应使用训练/验证地图，并以新的独立测试集做最终验证。</p></section>
<section><h2>全部失败、超时与异常</h2>{table(['方法','地图尺寸','seed','结束状态','Cfree','终点距离','步数'],failure_rows) if failure_rows else '<p>已有记录中无任务失败；仍应先查看完整性状态确认是否全部测试已运行。</p>'}{error_html}</section>
<section><h2>逐地图完整结果</h2>{table(['方法','尺寸','seed','状态','目标且≥95%','Cfree','路径长度','步数','秒数'],all_rows)}<details><summary>实验来源与文件指纹</summary><p>运行目录：<code>{escape(run_dir)}</code></p><pre>{escape(json.dumps(provenance,ensure_ascii=False,indent=2))}</pre><p>输入：models/training_summary.json、models/bc_training.jsonl、models/iql_training.jsonl、evaluation/evaluation.json，以及 data/manifest.json 与对应 trajectory.npz。未修改输入文件。</p></details></section>
<footer>自动生成的研究记录；保留失败与不完整状态，未开展统计显著性或多训练种子推断。</footer></main></body></html>'''
    path = output/'REPORT.html'
    path.write_text(report, encoding='utf-8')
    return dict(report=str(path), complete=complete, warnings=warnings,
                completed_episodes=len(episodes), planned_episodes=(4*total if total else None),
                fixed_example_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    result = build_report(args.run_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

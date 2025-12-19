import os
import json
import argparse
import shutil
from pathlib import Path

from train import SimpleWordleTrainer
from evaluate import ModelEvaluator
from utils.visualization import TrainingVisualizer, DataExplorationVisualizer


def _move_if_exists(src, dst):
    try:
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
    except Exception:
        pass


def generate_dashboard(model_results_dir, model_type='lstm'):
    """Create a simple HTML dashboard showing metrics and images saved in model_results_dir."""
    model_results_dir = Path(model_results_dir)
    metrics_path = model_results_dir / 'metrics.json'
    # Read metrics
    metrics = None
    if metrics_path.exists():
        try:
            with open(metrics_path, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

    # List images
    images = sorted([p.name for p in model_results_dir.glob('*.png')])
    interactive = model_results_dir / 'interactive_predictions.html'

    # Build HTML
    html_lines = [
        '<!doctype html>',
        '<html>',
        '<head>',
        '  <meta charset="utf-8">',
        f'  <title>Results Dashboard - {model_type.upper()}</title>',
        '  <style> body { font-family: Arial, sans-serif; padding: 20px }',
        '  .metrics { margin-bottom: 20px; }',
        '  .metric-table td, .metric-table th { padding: 6px 10px; border: 1px solid #ddd; }',
        '  .images { display: flex; flex-wrap: wrap; gap: 10px; }',
        '  .images img { max-width: 600px; border: 1px solid #ccc; padding: 4px; background: #fff }',
        '  </style>',
        '</head>',
        '<body>',
        f'  <h1>Model Results - {model_type.upper()}</h1>'
    ]

    if metrics is not None:
        html_lines.append('<div class="metrics">')
        html_lines.append('<h2>Metrics</h2>')
        html_lines.append('<table class="metric-table">')
        html_lines.append('<tr><th>Dimension</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>')
        for k, v in (metrics.items() if isinstance(metrics, dict) else []):
            # skip invalid rows
            pass
        # add overall
        if 'overall' in (metrics or {}):
            overall = metrics['overall']
            html_lines.append(f"<tr><td>Overall</td><td>{overall.get('mae', ''):.4f}</td><td>{overall.get('rmse', ''):.4f}</td><td>{overall.get('r2', ''):.4f}</td></tr>")
        # add per-dim
        for i in range(7):
            key = f'dim_{i+1}'
            if metrics and key in metrics:
                v = metrics[key]
                html_lines.append(f"<tr><td>{key}</td><td>{v.get('mae', ''):.4f}</td><td>{v.get('rmse', ''):.4f}</td><td>{v.get('r2', ''):.4f}</td></tr>")
        html_lines.append('</table>')
        html_lines.append('</div>')

    # images
    if images:
        html_lines.append('<div class="images">')
        for img in images:
            html_lines.append(f'<div><img src="{img}" alt="{img}"/></div>')
        html_lines.append('</div>')

    # interactive link
    if interactive.exists():
        html_lines.append(f'<p><a href="{interactive.name}" target="_blank">Open interactive predictions</a></p>')

    html_lines.append('</body>')
    html_lines.append('</html>')

    out = model_results_dir / 'dashboard.html'
    try:
        with open(out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(html_lines))
    except Exception:
        pass


def run(model_type='lstm', force_retrain=False, results_dir='results', visualize=False):
    os.makedirs('models', exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 训练
    if force_retrain or not os.path.exists(f'models/best_{model_type}_model.pth'):
        print(f"Training {model_type} model...")
        if model_type == 'lstm':
            trainer = SimpleWordleTrainer(show_plots=visualize)
            trainer.train()
        else:
            # 如果没有 transformer trainer 实现，提示并跳过
            print('Transformer training not implemented in SimpleWordleTrainer. Skipping training.')
    else:
        print(f"Found existing model models/best_{model_type}_model.pth, skipping training.")

    # 评估：使用固定结果目录 results/<model>/ 并在每次运行前清空以实现覆盖
    model_results_dir = os.path.join(results_dir, model_type)
    if os.path.exists(model_results_dir):
        try:
            shutil.rmtree(model_results_dir)
        except Exception:
            pass
    os.makedirs(model_results_dir, exist_ok=True)

    evaluator = ModelEvaluator()
    metrics, predictions, targets = evaluator.evaluate_model(model_type, output_dir=model_results_dir)
    if metrics is None:
        print('Evaluation failed (model missing).')
        return

    out_path = os.path.join(model_results_dir, 'metrics.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Saved metrics to: {out_path}")

    # 生成更多可视化
    if visualize:
        try:
            vis = TrainingVisualizer()
            # 1) predictions vs actuals
            vis.plot_predictions_vs_actuals(predictions, targets)
            _move_if_exists('predictions_vs_actuals.png', os.path.join(model_results_dir, 'predictions_vs_actuals.png'))

            # 2) interactive
            feature_names = ['1 try','2 tries','3 tries','4 tries','5 tries','6 tries','X']
            dates = list(range(predictions.shape[0]))
            vis.create_interactive_prediction_plot(dates, targets, predictions, feature_names)
            _move_if_exists('interactive_predictions.html', os.path.join(model_results_dir, 'interactive_predictions.html'))

            # 3) If training curves exist at root (trainer ran with show_plots), move them
            _move_if_exists('training_curves.png', os.path.join(model_results_dir, 'training_curves.png'))
        except Exception:
            pass

        # 使用额外的探索性可视化（如果可用）
        try:
            data_vis = DataExplorationVisualizer()
            # 尝试加载一些 processed 数据并绘图（如果存在）
            import pandas as pd
            processed_path = os.path.join('processed', 'wordle_processed.csv')
            if os.path.exists(processed_path):
                df = pd.read_csv(processed_path)
                data_vis.plot_word_difficulty_analysis(df)
                _move_if_exists('word_difficulty_analysis.png', os.path.join(model_results_dir, 'word_difficulty_analysis.png'))
        except Exception:
            pass

    # Dashboard
    try:
        generate_dashboard(model_results_dir, model_type=model_type)
    except Exception:
        pass

    # Create a top level index for all models in the results dir linking to each dashboard
    if visualize:
        try:
            results_root = Path(results_dir)
            index_lines = [
                '<!doctype html>',
                '<html>',
                '<head><meta charset="utf-8"><title>Results Index</title></head>',
                '<body><h1>Models Results Index</h1><ul>'
            ]
            for sub in sorted(results_root.iterdir()):
                if sub.is_dir():
                    dash = sub / 'dashboard.html'
                    if dash.exists():
                        index_lines.append(f'<li><a href="{sub.name}/dashboard.html">{sub.name.upper()}</a></li>')
            index_lines.append('</ul></body></html>')
            with open(os.path.join(results_dir, 'index.html'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(index_lines))
        except Exception:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['lstm', 'transformer'], default='lstm')
    parser.add_argument('--force-retrain', action='store_true')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--visualize', action='store_true', help='Enable additional visualizations and create dashboards')
    args = parser.parse_args()

    run(model_type=args.model, force_retrain=args.force_retrain, results_dir=args.results_dir, visualize=args.visualize)

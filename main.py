"""Main CLI orchestrator for lattice optimization framework.

Usage:
    python main.py info                          # Show RVE info
    python main.py generate --n-samples 1500     # Generate dataset
    python main.py train-forward                 # Train MLP, GPR, GNN
    python main.py train-inverse                 # Train CGAN, CVAE, Diffusion
    python main.py generate-designs              # Generate new designs via inverse models
    python main.py visualize                     # Generate all visualizations
    python main.py pipeline                      # Run full pipeline
"""

import argparse
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (N_VERTICES, RVE_SIZE, TRUSS_DIAMETER,
                     DEFAULT_N_SAMPLES, VIS_DIR, MODEL_DIR, DATA_DIR, DEVICE)
from data.rve import VERTICES, ELEMENTS, ELEMENT_LENGTHS, N_ELEMENTS
from data.fingerprint import (encode_fingerprint, decode_fingerprint,
                                random_fingerprint_symmetric)
from data.dataset import (generate_dataset, load_dataset, split_dataset,
                           get_features_targets)
from simulation.compression import run_compression_test
from utils.maxwell import maxwell_from_fingerprint
from utils.validation import validate_design, filter_valid_designs
from utils.metrics import per_target_metrics


def cmd_info(args):
    """Show RVE and framework information."""
    print("=" * 60)
    print("Lattice Optimization Framework")
    print("=" * 60)
    print(f"\nRVE Configuration:")
    print(f"  Grid: 3x3x3 = {N_VERTICES} vertices")
    print(f"  Size: {RVE_SIZE}x{RVE_SIZE}x{RVE_SIZE} mm")
    print(f"  Truss diameter: {TRUSS_DIAMETER} mm")
    print(f"  Total possible elements: {N_ELEMENTS}")
    print(f"  Fingerprint vector length: {N_ELEMENTS}")
    print(f"\nElement types:")
    unique_lengths = np.unique(np.round(ELEMENT_LENGTHS, 4))
    for l in unique_lengths:
        count = np.sum(np.isclose(ELEMENT_LENGTHS, l))
        print(f"  Length {l:.4f} mm: {count} elements")
    print(f"\nMaterial: PLA")
    print(f"  E = 1.42 GPa, nu = 0.3, rho = 1200 kg/m^3")
    print(f"  Tensile strength: 33 MPa")
    print(f"  Compressive strength: 48 MPa")
    print(f"\nDevice: {DEVICE}")


def cmd_generate(args):
    """Generate dataset of lattice configurations with FEA results."""
    print(f"Generating dataset with {args.n_samples} samples...")
    df = generate_dataset(
        n_samples=args.n_samples,
        min_elements=args.min_elements,
        max_elements=args.max_elements,
        use_ansys=args.ansys,
        symmetric=args.symmetric,
        n_workers=args.workers,
        save_path=args.output,
        save_vis=not args.no_vis,
        verbose=True
    )
    print(f"\nDataset saved. Shape: {df.shape}")


def cmd_train_forward(args):
    """Train forward regression models (MLP, GPR, GNN)."""
    print("Loading dataset...")
    df = load_dataset(args.data)
    train_df, val_df, test_df = split_dataset(df)

    use_gf = getattr(args, 'graph_features', False)
    X_train, y_train = get_features_targets(train_df, use_graph_features=use_gf)
    X_val, y_val = get_features_targets(val_df, use_graph_features=use_gf)
    X_test, y_test = get_features_targets(test_df, use_graph_features=use_gf)

    input_dim = X_train.shape[1]
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    if use_gf:
        from data.dataset import N_GRAPH_FEATURES
        print(f"Features: {input_dim - N_GRAPH_FEATURES} fingerprint + {N_GRAPH_FEATURES} graph = {input_dim}")

    histories = {}
    all_metrics = {}

    # --- MLP ---
    if 'mlp' in args.models:
        print("\n" + "=" * 40)
        print("Training MLP...")
        from models.forward.mlp import MLPTrainer
        mlp = MLPTrainer(input_dim=input_dim,
                         log_transform_strength=getattr(args, 'log_strength', False))
        hist = mlp.fit(X_train, y_train, X_val, y_val, n_epochs=args.epochs)
        metrics = mlp.get_metrics(X_test, y_test)
        mlp.save()
        histories['MLP'] = hist
        all_metrics['MLP'] = metrics
        print(f"  MLP Test R2: mass={metrics['mass']['r2']:.4f}, "
              f"strength={metrics['compressive_strength']['r2']:.4f}")

    # --- GPR ---
    if 'gpr' in args.models:
        print("\n" + "=" * 40)
        print("Training GPR...")
        from models.forward.gpr import GPRForwardModel
        gpr = GPRForwardModel()
        gpr.fit(X_train, y_train, verbose=True)
        metrics = gpr.get_metrics(X_test, y_test)
        gpr.save()
        all_metrics['GPR'] = metrics
        print(f"  GPR Test R2: mass={metrics['mass']['r2']:.4f}, "
              f"strength={metrics['compressive_strength']['r2']:.4f}")

    # --- GNN ---
    if 'gnn' in args.models:
        print("\n" + "=" * 40)
        print("Training GNN...")
        try:
            from models.forward.gnn import GNNTrainer
            gnn = GNNTrainer()
            hist = gnn.fit(X_train, y_train, X_val, y_val, n_epochs=args.epochs)
            metrics = gnn.get_metrics(X_test, y_test)
            gnn.save()
            histories['GNN'] = hist
            all_metrics['GNN'] = metrics
            print(f"  GNN Test R2: mass={metrics['mass']['r2']:.4f}, "
                  f"strength={metrics['compressive_strength']['r2']:.4f}")
        except (ImportError, OSError) as e:
            print(f"  GNN skipped: {e}")

    # Save metrics
    print("\n" + "=" * 40)
    print("Forward Model Comparison:")
    for name, m in all_metrics.items():
        print(f"  {name}:")
        for target, vals in m.items():
            print(f"    {target}: R2={vals['r2']:.4f}, MAE={vals['mae']:.4f}, RMSE={vals['rmse']:.4f}")

    # Plot training curves
    if histories:
        from visualization.training import plot_all_training_curves
        plot_all_training_curves(histories, save_dir=str(VIS_DIR))

    # Plot predictions vs actual
    if 'mlp' in args.models:
        from visualization.results import plot_predictions_vs_actual
        pred = mlp.predict(X_test)
        plot_predictions_vs_actual(y_test, pred, model_name="MLP",
                                    save_path=str(VIS_DIR / "mlp_pred_vs_actual.png"))

    return all_metrics


def cmd_train_inverse(args):
    """Train inverse generative models (CGAN, CVAE, Diffusion)."""
    print("Loading dataset...")
    df = load_dataset(args.data)
    train_df, val_df, test_df = split_dataset(df)

    X_train, y_train = get_features_targets(train_df)
    X_val, y_val = get_features_targets(val_df)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    histories = {}

    # --- CGAN ---
    if 'cgan' in args.models:
        print("\n" + "=" * 40)
        print("Training CGAN (WGAN-GP)...")
        from models.inverse.cgan import CGANTrainer
        mlp_path = str(MODEL_DIR / "mlp_forward.pt")
        cgan = CGANTrainer(
            mlp_path=mlp_path,
            strength_weight=args.strength_weight,
            density_weight=args.density_weight,
            connectivity_weight=args.connectivity_weight,
        )
        hist = cgan.fit(X_train, y_train, n_epochs=args.epochs, verbose=True)
        cgan.save()
        histories['CGAN'] = hist
        print("  CGAN training complete.")

    # --- CVAE ---
    if 'cvae' in args.models:
        print("\n" + "=" * 40)
        print("Training CVAE...")
        from models.inverse.cvae import CVAETrainer
        mlp_path = str(MODEL_DIR / "mlp_forward.pt")
        cvae = CVAETrainer(
            mlp_path=mlp_path,
            strength_weight=args.strength_weight,
            density_weight=args.density_weight,
            connectivity_weight=args.connectivity_weight,
        )
        hist = cvae.fit(X_train, y_train, X_val, y_val,
                         n_epochs=args.epochs, verbose=True)
        cvae.save()
        histories['CVAE'] = hist
        print("  CVAE training complete.")

    # --- Diffusion ---
    if 'diffusion' in args.models:
        print("\n" + "=" * 40)
        print("Training Diffusion Model...")
        from models.inverse.diffusion import DiffusionTrainer
        diff = DiffusionTrainer(
            mlp_path=str(MODEL_DIR / "mlp_forward.pt"),
            strength_weight=args.strength_weight,
            density_weight=args.density_weight,
            connectivity_weight=args.connectivity_weight,
        )
        hist = diff.fit(X_train, y_train, X_val, y_val,
                         n_epochs=args.epochs, verbose=True)
        diff.save()
        histories['Diffusion'] = hist
        print("  Diffusion training complete.")

    # Plot training curves
    if histories:
        from visualization.training import plot_all_training_curves
        plot_all_training_curves(histories, save_dir=str(VIS_DIR))

    return histories


def cmd_generate_designs(args):
    """Generate new lattice designs using trained inverse models."""
    print(f"Target properties: mass={args.target_mass} kg, "
          f"strength={args.target_strength} MPa")

    target = np.array([[args.target_mass, args.target_strength]])
    n_gen = args.n_generate

    generated = {}

    model_map = {
        'cgan': ('CGAN', 'models.inverse.cgan', 'CGANTrainer', 'cgan.pt'),
        'cvae': ('CVAE', 'models.inverse.cvae', 'CVAETrainer', 'cvae.pt'),
        'diffusion': ('Diffusion', 'models.inverse.diffusion', 'DiffusionTrainer', 'diffusion.pt'),
    }
    for key in args.model:
        name, mod_path, cls_name, file_name = model_map[key]
        model_file = str(MODEL_DIR / file_name)
        if os.path.exists(model_file):
            print(f"\nGenerating with {name}...")
            mod = __import__(mod_path, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            model = cls()
            model.load(model_file)
            fps = model.generate(np.tile(target, (n_gen, 1)))
            generated[name] = fps
            print(f"  Generated {len(fps)} designs")

    if not generated:
        print("No trained inverse models found. Run 'train-inverse' first.")
        return

    # Validate generated designs
    print("\n" + "=" * 40)
    print("Validation Results:")
    valid_ratios = {}
    for name, fps in generated.items():
        valid_count = 0
        stretching = 0
        bending = 0
        for fp in fps:
            result = validate_design(fp)
            if result['valid']:
                valid_count += 1
                mw = maxwell_from_fingerprint(fp)
                if mw['classification'] == 'stretching_dominant':
                    stretching += 1
                elif mw['classification'] == 'bending_dominant':
                    bending += 1
        ratio = valid_count / len(fps)
        valid_ratios[name] = ratio
        print(f"  {name}: {valid_count}/{len(fps)} valid ({ratio:.1%})")
        print(f"    Stretching dominant: {stretching}, Bending dominant: {bending}")

    # Visualize
    from visualization.comparison import plot_inverse_model_comparison
    plot_inverse_model_comparison(generated, valid_ratios,
                                   save_path=str(VIS_DIR / "inverse_comparison.png"))

    # --- Comprehensive Evaluation ---
    try:
        from evaluation.generator_eval import GeneratorEvaluator
        evaluator = GeneratorEvaluator()
        results = evaluator.evaluate_all(generated, target)
        evaluator.print_report(results)
        evaluator.save_results(results, str(VIS_DIR), target_properties=target)
    except FileNotFoundError as e:
        print(f"\n  Evaluation skipped: {e}")
        print("  (Ensure MLP forward model is trained)")

    # Save generated designs
    for name, fps in generated.items():
        save_path = str(DATA_DIR / f"generated_{name.lower()}.csv")
        fp_cols = [f"elem_{i+1}" for i in range(N_ELEMENTS)]
        pd.DataFrame(fps, columns=fp_cols).to_csv(save_path, index=False)
        print(f"\n  Saved {name} designs to {save_path}")


def cmd_evaluate(args):
    """Comprehensive evaluation of generated designs."""
    from evaluation.generator_eval import GeneratorEvaluator

    target = np.array([[args.target_mass, args.target_strength]])
    n_gen = args.n_generate

    evaluator = GeneratorEvaluator()

    # Generate designs for each model
    generated = {}
    model_map = {
        'cgan': ('CGAN', 'models.inverse.cgan', 'CGANTrainer', 'cgan.pt'),
        'cvae': ('CVAE', 'models.inverse.cvae', 'CVAETrainer', 'cvae.pt'),
        'diffusion': ('Diffusion', 'models.inverse.diffusion', 'DiffusionTrainer', 'diffusion.pt'),
    }
    for key in args.model:
        name, mod_path, cls_name, file_name = model_map[key]
        model_file = str(MODEL_DIR / file_name)
        if os.path.exists(model_file):
            mod = __import__(mod_path, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            model = cls()
            model.load(model_file)
            fps = model.generate(np.tile(target, (n_gen, 1)))
            generated[name] = fps
            print(f"  Generated {len(fps)} designs with {name}")

    if not generated:
        print("No trained models found. Run 'train-inverse' and 'generate-designs' first.")
        return

    # Basic evaluation
    results = evaluator.evaluate_all(generated, target)
    evaluator.print_report(results)

    # Generalization test
    if args.generalization:
        conditions = evaluator.generate_test_conditions(n_conditions=args.n_conditions)
        print("\n  Generalization test conditions:")
        for m, s in conditions:
            in_dist = evaluator._is_in_distribution(m, s)
            print(f"    mass={m:.6f} kg, strength={s:.1f} MPa "
                  f"({'in-dist' if in_dist else 'out-of-dist'})")

        gen_results = evaluator.evaluate_all(
            generated, target,
            generalization_conditions=conditions,
            n_per_condition=n_gen)
        evaluator.print_generalization_report(gen_results.get('_generalization', []))

        # Plot generalization
        from visualization.evaluation import plot_generalization
        plot_generalization(gen_results.get('_generalization', []),
                            save_path=str(VIS_DIR / "eval_generalization.png"))

    evaluator.save_results(results, str(VIS_DIR), target_properties=target)
    print(f"\n  Results saved to {VIS_DIR}")


def cmd_visualize(args):
    """Generate all visualizations."""
    from visualization.lattice_3d import visualize_lattice

    # Visualize a few symmetric example lattices
    print("Generating example lattice visualizations...")
    for i in range(3):
        fp = random_fingerprint_symmetric((15, 50))
        save_path = str(VIS_DIR / f"example_lattice_{i+1}.png")
        try:
            visualize_lattice(fp, title=f"Example Lattice {i+1}",
                               save_path=save_path, show=False)
            print(f"  Saved: {save_path}")
        except Exception as e:
            print(f"  PyVista visualization skipped: {e}")

    # Visualize dataset distribution if exists
    dataset_path = str(DATA_DIR / "lattice_dataset.csv")
    if os.path.exists(dataset_path):
        print("\nGenerating dataset distribution plots...")
        df = load_dataset(dataset_path)
        from visualization.results import plot_property_distribution
        from config import RVE_SIZE, DENSITY
        props = df[['mass', 'compressive_strength']].values

        fp_cols = [c for c in df.columns if c.startswith('elem_')]
        n_elem = df[fp_cols].to_numpy(dtype=float).sum(axis=1)
        vol = RVE_SIZE ** 3
        max_mass = vol * DENSITY
        rel_dens = df['mass'].to_numpy(dtype=float) / max_mass

        plot_property_distribution(props,
                                    save_path=str(VIS_DIR / "property_distribution.png"),
                                    n_elements=n_elem,
                                    rel_density=rel_dens)

        # Print strength distribution
        strength = df['compressive_strength'].values
        bins = [0, 2, 4, 6, 8, 10, float('inf')]
        labels = ['0-2', '2-4', '4-6', '6-8', '8-10', '10+']
        n_total = len(strength)
        print(f"\nCompressive Strength Distribution (MPa):")
        print(f"  {'Range':<10} {'Count':>6} {'Percent':>8}")
        sep = "  " + "-" * 26
        print(sep)
        for lo, hi, label in zip(bins, bins[1:], labels):
            count = int(np.sum((strength >= lo) & (strength < hi)))
            pct = count / n_total * 100
            print(f"  {label:<10} {count:>6} {pct:>7.1f}%")
        print(sep)
        print(f"  {'Total':<10} {n_total:>6}")
        print(f"  Mean: {strength.mean():.2f} MPa, Std: {strength.std():.2f} MPa, "
              f"Max: {strength.max():.2f} MPa")

    print("\nVisualization complete. Check output/visualization/")


def cmd_pipeline(args):
    """Run the full pipeline: generate -> train forward -> train inverse -> generate designs."""
    print("=" * 60)
    print("Running Full Pipeline")
    print("=" * 60)

    # Step 1: Generate dataset
    print("\n[Step 1/5] Generating dataset...")
    args_gen = argparse.Namespace(
        n_samples=args.n_samples,
        min_elements=5, max_elements=60,
        ansys=False, output=None, no_vis=False,
        workers=args.workers
    )
    cmd_generate(args_gen)

    # Step 2: Train forward models
    print("\n[Step 2/5] Training forward models...")
    args_fwd = argparse.Namespace(
        data=None, models=['mlp', 'gpr', 'gnn'],
        epochs=args.epochs
    )
    cmd_train_forward(args_fwd)

    # Step 3: Train inverse models
    print("\n[Step 3/5] Training inverse models...")
    args_inv = argparse.Namespace(
        data=None, models=['cgan', 'cvae', 'diffusion'],
        epochs=args.epochs,
        strength_weight=5.0,
        density_weight=2.0,
        connectivity_weight=1.0,
    )
    cmd_train_inverse(args_inv)

    # Step 4: Generate designs
    print("\n[Step 4/5] Generating new designs...")
    args_gen_d = argparse.Namespace(
        model=['cgan', 'cvae', 'diffusion'],
        target_mass=0.001, target_strength=1.0,
        n_generate=100
    )
    cmd_generate_designs(args_gen_d)

    # Step 5: Evaluate
    print("\n[Step 5/5] Evaluating generated designs...")
    args_eval = argparse.Namespace(
        model=['cgan', 'cvae', 'diffusion'],
        target_mass=0.001, target_strength=1.0,
        n_generate=100, generalization=True, n_conditions=8
    )
    cmd_evaluate(args_eval)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Lattice Unit Cell Optimization Framework"
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # info
    subparsers.add_parser('info', help='Show RVE and framework info')

    # generate
    p_gen = subparsers.add_parser('generate', help='Generate dataset')
    p_gen.add_argument('--n-samples', type=int, default=DEFAULT_N_SAMPLES)
    p_gen.add_argument('--min-elements', type=int, default=20)
    p_gen.add_argument('--max-elements', type=int, default=60)
    p_gen.add_argument('--ansys', action='store_true')
    p_gen.add_argument('--output', type=str, default=None)
    p_gen.add_argument('--no-vis', action='store_true',
                        help='Skip per-sample visualization')
    p_gen.add_argument('--symmetric', action='store_true',
                        help='Generate symmetric structures (octant + mirror)')
    p_gen.add_argument('--workers', type=int, default=None,
                        help='Number of parallel FEA workers (default: all CPUs)')

    # train-forward
    p_fwd = subparsers.add_parser('train-forward', help='Train forward models')
    p_fwd.add_argument('--data', type=str, default=None)
    p_fwd.add_argument('--models', nargs='+', default=['mlp', 'gpr', 'gnn'],
                        choices=['mlp', 'gpr', 'gnn'])
    p_fwd.add_argument('--epochs', type=int, default=200)
    p_fwd.add_argument('--graph-features', action='store_true',
                        help='Append graph features (Maxwell, connected components, etc.) to fingerprint')
    p_fwd.add_argument('--log-strength', action='store_true',
                        help='Apply log1p transform to compressive strength target')

    # train-inverse
    p_inv = subparsers.add_parser('train-inverse', help='Train inverse models')
    p_inv.add_argument('--data', type=str, default=None)
    p_inv.add_argument('--models', nargs='+', default=['cgan', 'cvae', 'diffusion'],
                        choices=['cgan', 'cvae', 'diffusion'])
    p_inv.add_argument('--epochs', type=int, default=200)
    p_inv.add_argument('--strength-weight', type=float, default=5.0,
                        help='Weight for frozen MLP strength prediction loss')
    p_inv.add_argument('--density-weight', type=float, default=3.0,
                        help='Weight for explicit density loss')
    p_inv.add_argument('--connectivity-weight', type=float, default=1.0,
                        help='Weight for differentiable connectivity loss')

    # generate-designs
    p_gd = subparsers.add_parser('generate-designs', help='Generate new designs')
    p_gd.add_argument('--model', nargs='+', default=['cgan', 'cvae', 'diffusion'],
                        choices=['cgan', 'cvae', 'diffusion'])
    p_gd.add_argument('--target-mass', type=float, default=0.001)
    p_gd.add_argument('--target-strength', type=float, default=1.0)
    p_gd.add_argument('--n-generate', type=int, default=100)

    # evaluate
    p_eval = subparsers.add_parser('evaluate', help='Evaluate generated designs')
    p_eval.add_argument('--model', nargs='+', default=['cgan', 'cvae', 'diffusion'],
                        choices=['cgan', 'cvae', 'diffusion'])
    p_eval.add_argument('--target-mass', type=float, default=0.001)
    p_eval.add_argument('--target-strength', type=float, default=1.0)
    p_eval.add_argument('--n-generate', type=int, default=100)
    p_eval.add_argument('--generalization', action='store_true',
                        help='Run generalization test across multiple conditions')
    p_eval.add_argument('--n-conditions', type=int, default=8)

    # visualize
    subparsers.add_parser('visualize', help='Generate visualizations')

    # pipeline
    p_pipe = subparsers.add_parser('pipeline', help='Run full pipeline')
    p_pipe.add_argument('--n-samples', type=int, default=100)
    p_pipe.add_argument('--epochs', type=int, default=50)
    p_pipe.add_argument('--workers', type=int, default=None,
                        help='Number of parallel FEA workers (default: all CPUs)')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        'info': cmd_info,
        'generate': cmd_generate,
        'train-forward': cmd_train_forward,
        'train-inverse': cmd_train_inverse,
        'generate-designs': cmd_generate_designs,
        'evaluate': cmd_evaluate,
        'visualize': cmd_visualize,
        'pipeline': cmd_pipeline,
    }

    commands[args.command](args)


if __name__ == '__main__':
    main()

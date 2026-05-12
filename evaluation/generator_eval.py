"""Comprehensive evaluation framework for generated lattice designs.

Evaluates inverse model outputs across 4 dimensions:
1. Condition Satisfaction Error — how close are generated properties to targets
2. Diversity — how many unique valid structures per condition
3. Feasibility — connectivity, isolation, Maxwell classification
4. Generalization — performance on unseen condition combinations
"""

import numpy as np
import json
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_DIR, DATA_DIR, N_ELEMENTS


class GeneratorEvaluator:
    """Comprehensive evaluation of inverse model outputs."""

    def __init__(self, mlp_path: str = None, dataset_path: str = None):
        from models.forward.mlp import MLPTrainer
        from data.dataset import load_dataset, get_features_targets

        if mlp_path is None:
            mlp_path = str(MODEL_DIR / "mlp_forward.pt")
        if dataset_path is None:
            dataset_path = str(DATA_DIR / "lattice_dataset.csv")

        self.mlp = MLPTrainer()
        self.mlp.load(mlp_path)

        df = load_dataset(dataset_path)
        self.train_X, self.train_y = get_features_targets(df)
        self.train_mass_range = (self.train_y[:, 0].min(), self.train_y[:, 0].max())
        self.train_strength_range = (self.train_y[:, 1].min(), self.train_y[:, 1].max())

        self.last_results = {}

    # --- Dimension 1: Condition Satisfaction Error ---

    def _compute_condition_error(self, fingerprints, target_properties):
        predicted = self.mlp.predict(fingerprints)
        n = len(fingerprints)

        mass_pred, strength_pred = predicted[:, 0], predicted[:, 1]
        mass_tgt, strength_tgt = target_properties[:, 0], target_properties[:, 1]

        mass_err_pct = np.abs(mass_pred - mass_tgt) / np.maximum(np.abs(mass_tgt), 1e-10) * 100
        strength_err_pct = np.abs(strength_pred - strength_tgt) / np.maximum(np.abs(strength_tgt), 1e-10) * 100

        within_pct = {}
        for t in [5, 10, 15, 20, 30]:
            mass_ok = np.mean(mass_err_pct <= t)
            strength_ok = np.mean(strength_err_pct <= t)
            within_pct[t] = {'mass': float(mass_ok), 'strength': float(strength_ok)}

        from utils.metrics import mae, rmse
        return {
            'predicted': predicted,
            'mae_mass': float(mae(mass_tgt, mass_pred)),
            'mae_strength': float(mae(strength_tgt, strength_pred)),
            'rmse_mass': float(rmse(mass_tgt, mass_pred)),
            'rmse_strength': float(rmse(strength_tgt, strength_pred)),
            'within_pct': within_pct,
            'max_error_mass': float(np.max(mass_err_pct)),
            'max_error_strength': float(np.max(strength_err_pct)),
            'median_error_pct_mass': float(np.median(mass_err_pct)),
            'median_error_pct_strength': float(np.median(strength_err_pct)),
        }

    # --- Dimension 2: Diversity ---

    def _compute_diversity(self, fingerprints):
        n = len(fingerprints)
        elem_counts = np.sum(fingerprints, axis=1)

        # Pairwise distances (vectorized)
        n_pairs = n * (n - 1) // 2
        jaccard_dists = np.empty(n_pairs)
        hamming_dists = np.empty(n_pairs)
        idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                inter = np.sum(np.minimum(fingerprints[i], fingerprints[j]))
                union = np.sum(np.maximum(fingerprints[i], fingerprints[j]))
                jaccard_dists[idx] = 1.0 - inter / max(union, 1)
                hamming_dists[idx] = np.sum(np.abs(fingerprints[i] - fingerprints[j]))
                idx += 1

        # Unique structures
        unique_set = set(fp.tobytes() for fp in fingerprints)
        n_unique = len(unique_set)

        return {
            'jaccard_distances': jaccard_dists,
            'jaccard_mean': float(np.mean(jaccard_dists)),
            'jaccard_std': float(np.std(jaccard_dists)),
            'jaccard_median': float(np.median(jaccard_dists)),
            'hamming_distances': hamming_dists,
            'hamming_mean': float(np.mean(hamming_dists)),
            'hamming_std': float(np.std(hamming_dists)),
            'n_unique': n_unique,
            'n_total': n,
            'unique_ratio': n_unique / n,
            'element_count_mean': float(np.mean(elem_counts)),
            'element_count_std': float(np.std(elem_counts)),
            'element_count_min': int(np.min(elem_counts)),
            'element_count_max': int(np.max(elem_counts)),
        }

    # --- Dimension 3: Feasibility ---

    def _compute_feasibility(self, fingerprints):
        from utils.validation import validate_design
        from utils.maxwell import maxwell_from_fingerprint

        n = len(fingerprints)
        n_valid = 0
        n_connectivity_fail = 0
        n_isolated_fail = 0
        n_empty = 0
        n_stretching = 0
        n_bending = 0
        n_just_rigid = 0
        n_out_of_bounds = 0
        elem_counts = []

        for fp in fingerprints:
            result = validate_design(fp)
            n_el = result['n_elements']
            elem_counts.append(n_el)

            if not result['has_elements']:
                n_empty += 1
            elif not result['connectivity']:
                n_connectivity_fail += 1
            elif not result['no_isolated_elements']:
                n_isolated_fail += 1
            else:
                n_valid += 1
                mw = maxwell_from_fingerprint(fp)
                cls = mw['classification']
                if cls == 'stretching_dominant':
                    n_stretching += 1
                elif cls == 'bending_dominant':
                    n_bending += 1
                else:
                    n_just_rigid += 1

            if n_el < 5 or n_el > 60:
                n_out_of_bounds += 1

        elem_counts = np.array(elem_counts)
        return {
            'n_total': n,
            'n_valid': n_valid,
            'validity_rate': n_valid / n,
            'n_connectivity_fail': n_connectivity_fail,
            'n_isolated_fail': n_isolated_fail,
            'n_empty': n_empty,
            'n_stretching': n_stretching,
            'n_bending': n_bending,
            'n_just_rigid': n_just_rigid,
            'n_out_of_bounds': n_out_of_bounds,
            'element_count_mean': float(np.mean(elem_counts)),
            'element_count_std': float(np.std(elem_counts)),
            'element_count_min': int(np.min(elem_counts)),
            'element_count_max': int(np.max(elem_counts)),
        }

    # --- Dimension 4: Generalization ---

    def _is_in_distribution(self, mass, strength, margin=0.05):
        mass_min, mass_max = self.train_mass_range
        strength_min, strength_max = self.train_strength_range
        mass_range = mass_max - mass_min
        strength_range = strength_max - strength_min
        in_mass = mass >= mass_min - margin * mass_range and mass <= mass_max + margin * mass_range
        in_strength = strength >= strength_min - margin * strength_range and strength <= strength_max + margin * strength_range
        return in_mass and in_strength

    def generate_test_conditions(self, n_conditions=8):
        mass_min, mass_max = self.train_mass_range
        strength_min, strength_max = self.train_strength_range

        # Grid: low/mid/high for each property, plus extrapolation
        mass_vals = [
            mass_min * 0.5,
            mass_min + 0.25 * (mass_max - mass_min),
            (mass_min + mass_max) / 2,
            mass_min + 0.75 * (mass_max - mass_min),
            mass_max * 1.2,
        ]
        strength_vals = [
            strength_min * 0.5,
            strength_min + 0.25 * (strength_max - strength_min),
            (strength_min + strength_max) / 2,
            strength_min + 0.75 * (strength_max - strength_min),
            strength_max * 1.2,
        ]

        # Pick a spread of conditions
        conditions = []
        # Corner cases + median + extrapolation
        pairs = [
            (mass_vals[0], strength_vals[0]),
            (mass_vals[0], strength_vals[4]),
            (mass_vals[4], strength_vals[0]),
            (mass_vals[4], strength_vals[4]),
            (mass_vals[2], strength_vals[2]),
            (mass_vals[1], strength_vals[3]),
            (mass_vals[3], strength_vals[1]),
            (mass_vals[2], strength_vals[4]),
        ]
        for m, s in pairs[:n_conditions]:
            conditions.append((float(m), float(s)))
        return conditions

    def _compute_generalization(self, generated_dict, target_properties,
                                generalization_conditions, n_per_condition):
        from models.inverse.cgan import CGANTrainer
        from models.inverse.cvae import CVAETrainer
        from models.inverse.diffusion import DiffusionTrainer

        model_classes = {
            'CGAN': (CGANTrainer, str(MODEL_DIR / "cgan.pt")),
            'CVAE': (CVAETrainer, str(MODEL_DIR / "cvae.pt")),
            'Diffusion': (DiffusionTrainer, str(MODEL_DIR / "diffusion.pt")),
        }

        conditions_results = []
        for mass, strength in generalization_conditions:
            target = np.array([[mass, strength]])
            target_tiled = np.tile(target, (n_per_condition, 1))
            in_dist = self._is_in_distribution(mass, strength)

            models_results = {}
            for model_name, (cls, path) in model_classes.items():
                if model_name not in generated_dict:
                    continue
                if not os.path.exists(path):
                    continue
                try:
                    model = cls()
                    model.load(path)
                    fps = model.generate(target_tiled)
                    model_results = {
                        'condition_error': self._compute_condition_error(fps, target_tiled),
                        'feasibility': self._compute_feasibility(fps),
                    }
                    models_results[model_name] = model_results
                except Exception:
                    continue

            conditions_results.append({
                'target': (mass, strength),
                'in_distribution': in_dist,
                'models': models_results,
            })

        return conditions_results

    # --- Orchestration ---

    def evaluate_model(self, fingerprints, target_properties, model_name="Model"):
        results = {
            'condition_error': self._compute_condition_error(fingerprints, target_properties),
            'diversity': self._compute_diversity(fingerprints),
            'feasibility': self._compute_feasibility(fingerprints),
        }

        # Overall score
        ce = results['condition_error']
        div = results['diversity']
        fea = results['feasibility']
        mean_err_pct = (ce['median_error_pct_mass'] + ce['median_error_pct_strength']) / 2
        cond_score = max(0, 1 - mean_err_pct / 100)
        div_score = div['unique_ratio']
        fea_score = fea['validity_rate']
        results['overall'] = 0.45 * cond_score + 0.20 * div_score + 0.35 * fea_score

        self.last_results[model_name] = results
        return results

    def evaluate_all(self, generated_dict, target_properties,
                     generalization_conditions=None, n_per_condition=50):
        all_results = {}
        for model_name, fps in generated_dict.items():
            target_tiled = np.tile(target_properties, (len(fps), 1))
            all_results[model_name] = self.evaluate_model(fps, target_tiled, model_name)

        if generalization_conditions:
            gen_results = self._compute_generalization(
                generated_dict, target_properties,
                generalization_conditions, n_per_condition)
            all_results['_generalization'] = gen_results

        return all_results

    # --- Reporting ---

    def print_report(self, results):
        for model_name, res in results.items():
            if model_name.startswith('_'):
                continue
            ce = res['condition_error']
            div = res['diversity']
            fea = res['feasibility']
            overall = res['overall']

            print(f"\n{'=' * 60}")
            print(f"  Evaluation Report: {model_name}")
            print(f"{'=' * 60}")

            print(f"\n1. CONDITION SATISFACTION ERROR")
            print(f"   Mass:       MAE = {ce['mae_mass']:.6f} kg,  RMSE = {ce['rmse_mass']:.6f} kg")
            print(f"   Strength:   MAE = {ce['mae_strength']:.4f} MPa,  RMSE = {ce['rmse_strength']:.4f} MPa")
            for t in [10, 20, 30]:
                w = ce['within_pct'][t]
                print(f"   Within {t}%:  Mass {w['mass']:.1%},  Strength {w['strength']:.1%}")

            print(f"\n2. DIVERSITY")
            print(f"   Unique structures: {div['n_unique']}/{div['n_total']} ({div['unique_ratio']:.1%})")
            print(f"   Jaccard distance:  mean={div['jaccard_mean']:.3f}, std={div['jaccard_std']:.3f}")
            print(f"   Hamming distance:  mean={div['hamming_mean']:.1f}, std={div['hamming_std']:.1f}")
            print(f"   Element count:     mean={div['element_count_mean']:.1f}, std={div['element_count_std']:.1f}")

            print(f"\n3. FEASIBILITY")
            print(f"   Valid designs:  {fea['n_valid']}/{fea['n_total']} ({fea['validity_rate']:.1%})")
            print(f"   Maxwell types:  Stretching={fea['n_stretching']}, "
                  f"Bending={fea['n_bending']}, Rigid={fea['n_just_rigid']}")
            print(f"   Element bounds: {fea['element_count_min']}-{fea['element_count_max']}, "
                  f"{fea['n_out_of_bounds']} out of [5,60]")

            print(f"\n{'=' * 60}")
            print(f"  Overall Score: {overall:.3f}")
            print(f"{'=' * 60}")

    def print_generalization_report(self, gen_results):
        print(f"\n{'=' * 60}")
        print(f"  GENERALIZATION REPORT")
        print(f"{'=' * 60}")

        for cond in gen_results:
            mass, strength = cond['target']
            in_dist = cond['in_distribution']
            tag = "IN-DIST" if in_dist else "OUT-OF-DIST"
            print(f"\n  Target: mass={mass:.6f} kg, strength={strength:.1f} MPa [{tag}]")

            for model_name, mres in cond['models'].items():
                ce = mres['condition_error']
                fea = mres['feasibility']
                print(f"    {model_name}: MAE_str={ce['mae_strength']:.4f}, "
                      f"valid={fea['validity_rate']:.0%}")

    # --- Save ---

    def save_results(self, results, save_dir, target_properties=None):
        os.makedirs(save_dir, exist_ok=True)

        # Save JSON (exclude raw arrays)
        json_results = {}
        for model_name, res in results.items():
            if model_name.startswith('_'):
                json_results[model_name] = '... (generalization data omitted)'
                continue
            json_results[model_name] = {
                'condition_error': {k: v for k, v in res['condition_error'].items()
                                    if k != 'predicted'},
                'diversity': {k: v for k, v in res['diversity'].items()
                              if not isinstance(v, np.ndarray)},
                'feasibility': res['feasibility'],
                'overall': res['overall'],
            }

        with open(os.path.join(save_dir, 'evaluation_results.json'), 'w') as f:
            json.dump(json_results, f, indent=2, default=str)

        # Plots
        from visualization.evaluation import (
            plot_condition_error, plot_diversity, plot_feasibility,
            plot_pareto_with_generated
        )

        # Collect all models' predictions for comparison scatter plot
        all_predicted = {}
        for model_name, res in results.items():
            if model_name.startswith('_'):
                continue
            ce = res['condition_error']
            if len(ce['predicted']) > 0:
                all_predicted[model_name] = ce['predicted']

        if all_predicted:
            tgt = target_properties if target_properties is not None else self.train_y[:1]
            plot_condition_error(
                all_predicted, tgt,
                os.path.join(save_dir, 'eval_condition_error_comparison.png'))

        for model_name, res in results.items():
            if model_name.startswith('_'):
                continue
            ce = res['condition_error']
            div = res['diversity']
            fea = res['feasibility']

            plot_diversity(
                div['jaccard_distances'], div['hamming_distances'],
                np.array([div['element_count_mean']]),  # placeholder
                model_name,
                os.path.join(save_dir, f'eval_diversity_{model_name}.png'))

            plot_feasibility(fea, model_name,
                             os.path.join(save_dir, f'eval_feasibility_{model_name}.png'))

        # Pareto with generated
        gen_for_pareto = {k: v['condition_error']['predicted']
                          for k, v in results.items()
                          if not k.startswith('_') and 'condition_error' in v}
        if gen_for_pareto:
            all_gen_props = np.vstack(list(gen_for_pareto.values()))
            plot_pareto_with_generated(
                self.train_y[:, 0], self.train_y[:, 1],
                gen_for_pareto,
                None,
                os.path.join(save_dir, 'eval_pareto_generated.png'))

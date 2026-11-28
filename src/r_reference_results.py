"""
Exact R / Paper reported results extracted directly from the commented outputs
in the official repository (`02_*.R`, `03_*.R`, `04_*.R`) for Rosińska & Smaga (2025).
"""

import pandas as pd


def get_r_baseline_test_results() -> pd.DataFrame:
    """Exact R results from `02_evaluation_test_set_{lr,rf,xgboost}.R`."""
    rows = [
        # Logistic Regression (02_evaluation_test_set_lr.R)
        {"model": "LR", "strategy": "standard", "accuracy": 0.9607667, "balanced_accuracy": 0.8122679, "sensitivity": 0.6343826, "specificity": 0.9901533, "precision": 0.8529571, "npv": 0.9678233, "f1_score": 0.7276093, "mcc": 0.7159657, "roc_auc": 0.9622624, "pr_auc": 0.8143332},
        {"model": "LR", "strategy": "reduced_features", "accuracy": 0.9607000, "balanced_accuracy": 0.8114972, "sensitivity": 0.6327684, "specificity": 0.9902260, "precision": 0.8535656, "npv": 0.9676881, "f1_score": 0.7267671, "mcc": 0.7152877, "roc_auc": 0.9613042, "pr_auc": 0.8118831},
        {"model": "LR", "strategy": "undersampling", "accuracy": 0.8882000, "balanced_accuracy": 0.8887582, "sensitivity": 0.8894270, "specificity": 0.8880895, "precision": 0.4171083, "npv": 0.9889141, "f1_score": 0.5678949, "mcc": 0.5618621, "roc_auc": 0.9623837, "pr_auc": 0.8128614},
        {"model": "LR", "strategy": "oversampling", "accuracy": 0.8882333, "balanced_accuracy": 0.8874912, "sensitivity": 0.8866021, "specificity": 0.8883802, "precision": 0.4169672, "npv": 0.9886377, "f1_score": 0.5671873, "mcc": 0.5606573, "roc_auc": 0.9625199, "pr_auc": 0.8126827},
        {"model": "LR", "strategy": "asymmetric", "accuracy": 0.9252333, "balanced_accuracy": 0.8747909, "sensitivity": 0.8143664, "specificity": 0.9352155, "precision": 0.5309129, "npv": 0.9824421, "f1_score": 0.6427775, "mcc": 0.6203238, "roc_auc": 0.9624468, "pr_auc": 0.8133431},
        {"model": "LR", "strategy": "smote", "accuracy": 0.8870000, "balanced_accuracy": 0.8835140, "sensitivity": 0.8793382, "specificity": 0.8876898, "precision": 0.4134725, "npv": 0.9879094, "f1_score": 0.5624677, "mcc": 0.5548614, "roc_auc": 0.9616294, "pr_auc": 0.8111828},
        {"model": "LR", "strategy": "avg_probabilities", "accuracy": 0.9423667, "balanced_accuracy": 0.8578729, "sensitivity": 0.7566586, "specificity": 0.9590873, "precision": 0.6247917, "npv": 0.9776658, "f1_score": 0.6844315, "mcc": 0.6566632, "roc_auc": 0.9624592, "pr_auc": 0.8143742},

        # Random Forest (02_evaluation_test_set_rf.R)
        {"model": "RF", "strategy": "standard", "accuracy": 0.9725667, "balanced_accuracy": 0.8484437, "sensitivity": 0.6997579, "specificity": 0.9971296, "precision": 0.9564258, "npv": 0.9736049, "f1_score": 0.8082032, "mcc": 0.8050632, "roc_auc": 0.9712395, "pr_auc": 0.8739949},
        {"model": "RF", "strategy": "reduced_features", "accuracy": 0.9690333, "balanced_accuracy": 0.8498229, "sensitivity": 0.7070218, "specificity": 0.9926241, "precision": 0.8961637, "npv": 0.9741130, "f1_score": 0.7904354, "mcc": 0.7803112, "roc_auc": 0.9655305, "pr_auc": 0.8584814},
        {"model": "RF", "strategy": "undersampling", "accuracy": 0.9010333, "balanced_accuracy": 0.9106249, "sensitivity": 0.9221146, "specificity": 0.8991352, "precision": 0.4514918, "npv": 0.9922611, "f1_score": 0.6061812, "mcc": 0.6036820, "roc_auc": 0.9775252, "pr_auc": 0.8805105},
        {"model": "RF", "strategy": "oversampling", "accuracy": 0.9631333, "balanced_accuracy": 0.8673551, "sensitivity": 0.7526231, "specificity": 0.9820871, "precision": 0.7909245, "npv": 0.9778236, "f1_score": 0.7712986, "mcc": 0.7515364, "roc_auc": 0.9746712, "pr_auc": 0.8715147},
        {"model": "RF", "strategy": "asymmetric", "accuracy": 0.9420667, "balanced_accuracy": 0.9036115, "sensitivity": 0.8575464, "specificity": 0.9496766, "precision": 0.6054131, "npv": 0.9866742, "f1_score": 0.7097528, "mcc": 0.6913368, "roc_auc": 0.9769651, "pr_auc": 0.8817439},
        {"model": "RF", "strategy": "smote", "accuracy": 0.9698000, "balanced_accuracy": 0.8539130, "sensitivity": 0.7150928, "specificity": 0.9927331, "precision": 0.8985801, "npv": 0.9748109, "f1_score": 0.7964045, "mcc": 0.7862625, "roc_auc": 0.9715835, "pr_auc": 0.8694444},
        {"model": "RF", "strategy": "avg_probabilities", "accuracy": 0.9589667, "balanced_accuracy": 0.8825270, "sensitivity": 0.7909605, "specificity": 0.9740935, "precision": 0.7332585, "npv": 0.9810444, "f1_score": 0.7610173, "mcc": 0.7392430, "roc_auc": 0.9775285, "pr_auc": 0.8816583},

        # XGBoost (02_evaluation_test_set_xgboost.R)
        {"model": "XGB", "strategy": "standard", "accuracy": 0.9734667, "balanced_accuracy": 0.8463637, "sensitivity": 0.6941082, "specificity": 0.9986193, "precision": 0.9783845, "npv": 0.9731605, "f1_score": 0.8120869, "mcc": 0.8118875, "roc_auc": 0.9801654, "pr_auc": 0.8896497},
        {"model": "XGB", "strategy": "reduced_features", "accuracy": 0.9736000, "balanced_accuracy": 0.8423970, "sensitivity": 0.6852300, "specificity": 0.9995640, "precision": 0.9929825, "npv": 0.9724284, "f1_score": 0.8108883, "mcc": 0.8130852, "roc_auc": 0.9781948, "pr_auc": 0.8825016},
        {"model": "XGB", "strategy": "undersampling", "accuracy": 0.9011000, "balanced_accuracy": 0.9159859, "sensitivity": 0.9338176, "specificity": 0.8981542, "precision": 0.4522181, "npv": 0.9934092, "f1_score": 0.6093483, "mcc": 0.6088919, "roc_auc": 0.9797502, "pr_auc": 0.8868109},
        {"model": "XGB", "strategy": "oversampling", "accuracy": 0.9079333, "balanced_accuracy": 0.9173233, "sensitivity": 0.9285714, "specificity": 0.9060751, "precision": 0.4709374, "npv": 0.9929521, "f1_score": 0.6249321, "mcc": 0.6222409, "roc_auc": 0.9800933, "pr_auc": 0.8892691},
        {"model": "XGB", "strategy": "asymmetric", "accuracy": 0.9453333, "balanced_accuracy": 0.9055755, "sensitivity": 0.8579500, "specificity": 0.9532011, "precision": 0.6227299, "npv": 0.9867599, "f1_score": 0.7216565, "mcc": 0.7031275, "roc_auc": 0.9799316, "pr_auc": 0.8886456},
        {"model": "XGB", "strategy": "smote", "accuracy": 0.9732000, "balanced_accuracy": 0.8486053, "sensitivity": 0.6993543, "specificity": 0.9978563, "precision": 0.9670759, "npv": 0.9735891, "f1_score": 0.8117096, "mcc": 0.8098404, "roc_auc": 0.9785514, "pr_auc": 0.8846284},
        {"model": "XGB", "strategy": "avg_probabilities", "accuracy": 0.9613333, "balanced_accuracy": 0.8834496, "sensitivity": 0.7901533, "specificity": 0.9767459, "precision": 0.7536567, "npv": 0.9810233, "f1_score": 0.7714736, "mcc": 0.7506167, "roc_auc": 0.9801196, "pr_auc": 0.8889809},
    ]
    return pd.DataFrame(rows)


def get_r_nested_cv_results() -> pd.DataFrame:
    """Exact R results from `03_evaluation_sncv_{lr,rf,xgboost}.R` (mean across 5 outer folds)."""
    rows = [
        # Logistic Regression (03_evaluation_sncv_lr.R)
        {"model": "LR", "strategy": "standard", "accuracy": 0.960, "balanced_accuracy": 0.809, "sensitivity": 0.626, "specificity": 0.991, "precision": 0.874, "npv": 0.966, "f1_score": 0.729, "mcc": 0.720, "roc_auc": 0.962, "pr_auc": 0.819},
        {"model": "LR", "strategy": "undersampling", "accuracy": 0.886, "balanced_accuracy": 0.885, "sensitivity": 0.883, "specificity": 0.886, "precision": 0.422, "npv": 0.988, "f1_score": 0.571, "mcc": 0.562, "roc_auc": 0.962, "pr_auc": 0.818},
        {"model": "LR", "strategy": "oversampling", "accuracy": 0.887, "balanced_accuracy": 0.885, "sensitivity": 0.882, "specificity": 0.887, "precision": 0.424, "npv": 0.988, "f1_score": 0.573, "mcc": 0.563, "roc_auc": 0.962, "pr_auc": 0.818},
        {"model": "LR", "strategy": "asymmetric", "accuracy": 0.926, "balanced_accuracy": 0.872, "sensitivity": 0.807, "specificity": 0.938, "precision": 0.549, "npv": 0.981, "f1_score": 0.654, "mcc": 0.628, "roc_auc": 0.962, "pr_auc": 0.818},
        {"model": "LR", "strategy": "smote", "accuracy": 0.890, "balanced_accuracy": 0.883, "sensitivity": 0.875, "specificity": 0.892, "precision": 0.432, "npv": 0.987, "f1_score": 0.578, "mcc": 0.567, "roc_auc": 0.962, "pr_auc": 0.818},
        {"model": "LR", "strategy": "avg_probabilities", "accuracy": 0.944, "balanced_accuracy": 0.858, "sensitivity": 0.753, "specificity": 0.962, "precision": 0.653, "npv": 0.976, "f1_score": 0.699, "mcc": 0.671, "roc_auc": 0.962, "pr_auc": 0.820},

        # Random Forest (03_evaluation_sncv_rf.R)
        {"model": "RF", "strategy": "standard", "accuracy": 0.9713429, "balanced_accuracy": 0.8367518, "sensitivity": 0.6741755, "specificity": 0.9993282, "precision": 0.9895489, "npv": 0.9702118, "f1_score": 0.8018980, "mcc": 0.8039595, "roc_auc": 0.9735793, "pr_auc": 0.8748929},
        {"model": "RF", "strategy": "undersampling", "accuracy": 0.899, "balanced_accuracy": 0.907, "sensitivity": 0.915, "specificity": 0.898, "precision": 0.458, "npv": 0.991, "f1_score": 0.610, "mcc": 0.604, "roc_auc": 0.976, "pr_auc": 0.878},
        {"model": "RF", "strategy": "oversampling", "accuracy": 0.937, "balanced_accuracy": 0.897, "sensitivity": 0.850, "specificity": 0.945, "precision": 0.593, "npv": 0.985, "f1_score": 0.699, "mcc": 0.678, "roc_auc": 0.975, "pr_auc": 0.875},
        {"model": "RF", "strategy": "asymmetric", "accuracy": 0.9430714, "balanced_accuracy": 0.8942319, "sensitivity": 0.8352260, "specificity": 0.9532379, "precision": 0.6275285, "npv": 0.9839830, "f1_score": 0.7163161, "mcc": 0.6942527, "roc_auc": 0.9753565, "pr_auc": 0.8778695},
        {"model": "RF", "strategy": "smote", "accuracy": 0.9696429, "balanced_accuracy": 0.8428390, "sensitivity": 0.6896635, "specificity": 0.9960146, "precision": 0.9421603, "npv": 0.9714917, "f1_score": 0.7962732, "mcc": 0.7914549, "roc_auc": 0.9728554, "pr_auc": 0.8700070},
        {"model": "RF", "strategy": "avg_probabilities", "accuracy": 0.961, "balanced_accuracy": 0.876, "sensitivity": 0.772, "specificity": 0.979, "precision": 0.776, "npv": 0.979, "f1_score": 0.774, "mcc": 0.753, "roc_auc": 0.976, "pr_auc": 0.879},

        # XGBoost (03_evaluation_sncv_xgboost.R)
        {"model": "XGB", "strategy": "standard", "accuracy": 0.9715429, "balanced_accuracy": 0.8417399, "sensitivity": 0.6849488, "specificity": 0.9985310, "precision": 0.9777594, "npv": 0.9711473, "f1_score": 0.8055015, "mcc": 0.8053011, "roc_auc": 0.9790026, "pr_auc": 0.8854965},
        {"model": "XGB", "strategy": "undersampling", "accuracy": 0.9037571, "balanced_accuracy": 0.9110406, "sensitivity": 0.9198322, "specificity": 0.9022491, "precision": 0.4697885, "npv": 0.9917029, "f1_score": 0.6218593, "mcc": 0.6159107, "roc_auc": 0.9783737, "pr_auc": 0.8835563},
        {"model": "XGB", "strategy": "oversampling", "accuracy": 0.9063000, "balanced_accuracy": 0.9120013, "sensitivity": 0.9188741, "specificity": 0.9051285, "precision": 0.4770263, "npv": 0.9916275, "f1_score": 0.6278942, "mcc": 0.6213761, "roc_auc": 0.9789111, "pr_auc": 0.8853373},
        {"model": "XGB", "strategy": "asymmetric", "accuracy": 0.9420143, "balanced_accuracy": 0.9001113, "sensitivity": 0.8494886, "specificity": 0.9507341, "precision": 0.6187966, "npv": 0.9853087, "f1_score": 0.7159336, "mcc": 0.6952492, "roc_auc": 0.9788206, "pr_auc": 0.8843373},
        {"model": "XGB", "strategy": "smote", "accuracy": 0.9709000, "balanced_accuracy": 0.8428320, "sensitivity": 0.6881330, "specificity": 0.9975309, "precision": 0.9632717, "npv": 0.9714005, "f1_score": 0.8026889, "mcc": 0.8005042, "roc_auc": 0.9778270, "pr_auc": 0.8811831},
        {"model": "XGB", "strategy": "avg_probabilities", "accuracy": 0.9601857, "balanced_accuracy": 0.8807004, "sensitivity": 0.7846904, "specificity": 0.9767103, "precision": 0.7602833, "npv": 0.9796656, "f1_score": 0.7722695, "mcc": 0.7505884, "roc_auc": 0.9787545, "pr_auc": 0.8849484},
    ]
    return pd.DataFrame(rows)


def get_r_tuned_test_results() -> pd.DataFrame:
    """Exact R results from `04_final_training_and_evaluation_{lr,rf,xgboost}.R`."""
    rows = [
        # Logistic Regression (04_final_training_and_evaluation_lr.R)
        {"model": "LR", "strategy": "standard", "accuracy": 0.9610000, "balanced_accuracy": 0.8098246, "sensitivity": 0.6287328, "specificity": 0.9909164, "precision": 0.8617257, "npv": 0.9673666, "f1_score": 0.7270182, "mcc": 0.7167610, "roc_auc": 0.9623408, "pr_auc": 0.8142629},
        {"model": "LR", "strategy": "undersampling", "accuracy": 0.8897000, "balanced_accuracy": 0.8855364, "sensitivity": 0.8805488, "specificity": 0.8905239, "precision": 0.4200192, "npv": 0.9880669, "f1_score": 0.5687476, "mcc": 0.5609493, "roc_auc": 0.9624476, "pr_auc": 0.8124659},
        {"model": "LR", "strategy": "oversampling", "accuracy": 0.8884333, "balanced_accuracy": 0.8874165, "sensitivity": 0.8861985, "specificity": 0.8886345, "precision": 0.4174111, "npv": 0.9886010, "f1_score": 0.5675152, "mcc": 0.5608847, "roc_auc": 0.9625201, "pr_auc": 0.8124726},
        {"model": "LR", "strategy": "asymmetric", "accuracy": 0.9256000, "balanced_accuracy": 0.8751744, "sensitivity": 0.8147700, "specificity": 0.9355788, "precision": 0.5324367, "npv": 0.9824863, "f1_score": 0.6440191, "mcc": 0.6215881, "roc_auc": 0.9625211, "pr_auc": 0.8128957},
        {"model": "LR", "strategy": "smote", "accuracy": 0.8896333, "balanced_accuracy": 0.8843984, "sensitivity": 0.8781275, "specificity": 0.8906693, "precision": 0.4196721, "npv": 0.9878299, "f1_score": 0.5679238, "mcc": 0.5597198, "roc_auc": 0.9622695, "pr_auc": 0.8126935},
        {"model": "LR", "strategy": "avg_probabilities", "accuracy": 0.9430000, "balanced_accuracy": 0.8591362, "sensitivity": 0.7586764, "specificity": 0.9595960, "precision": 0.6283422, "npv": 0.9778584, "f1_score": 0.6873857, "mcc": 0.6598615, "roc_auc": 0.9625948, "pr_auc": 0.8147108},

        # Random Forest (04_final_training_and_evaluation_rf.R)
        {"model": "RF", "strategy": "standard", "accuracy": 0.9735000, "balanced_accuracy": 0.8441786, "sensitivity": 0.6892655, "specificity": 0.9990916, "precision": 0.9855741, "npv": 0.9727598, "f1_score": 0.8112087, "mcc": 0.8122044, "roc_auc": 0.9763295, "pr_auc": 0.8817286},
        {"model": "RF", "strategy": "undersampling", "accuracy": 0.9049000, "balanced_accuracy": 0.9129159, "sensitivity": 0.9225182, "specificity": 0.9033137, "precision": 0.4620982, "npv": 0.9923362, "f1_score": 0.6157576, "mcc": 0.6126063, "roc_auc": 0.9780982, "pr_auc": 0.8827187},
        {"model": "RF", "strategy": "oversampling", "accuracy": 0.9350333, "balanced_accuracy": 0.9021651, "sensitivity": 0.8627926, "specificity": 0.9415377, "precision": 0.5705898, "npv": 0.9870491, "f1_score": 0.6869076, "mcc": 0.6697207, "roc_auc": 0.9768151, "pr_auc": 0.8816437},
        {"model": "RF", "strategy": "asymmetric", "accuracy": 0.9458667, "balanced_accuracy": 0.8968694, "sensitivity": 0.8381759, "specificity": 0.9555628, "precision": 0.6293939, "npv": 0.9849813, "f1_score": 0.7189339, "mcc": 0.6983219, "roc_auc": 0.9775184, "pr_auc": 0.8824826},
        {"model": "RF", "strategy": "smote", "accuracy": 0.9714667, "balanced_accuracy": 0.8511491, "sensitivity": 0.7070218, "specificity": 0.9952765, "precision": 0.9309245, "npv": 0.9741802, "f1_score": 0.8036697, "mcc": 0.7972788, "roc_auc": 0.9741755, "pr_auc": 0.8725667},
        {"model": "RF", "strategy": "avg_probabilities", "accuracy": 0.9617333, "balanced_accuracy": 0.8799955, "sensitivity": 0.7820823, "specificity": 0.9779086, "precision": 0.7611940, "npv": 0.9803307, "f1_score": 0.7714968, "mcc": 0.7507011, "roc_auc": 0.9781840, "pr_auc": 0.8843352},

        # XGBoost (04_final_training_and_evaluation_xgboost.R)
        {"model": "XGB", "strategy": "standard", "accuracy": 0.9733667, "balanced_accuracy": 0.8494306, "sensitivity": 0.7009685, "specificity": 0.9978926, "precision": 0.9676880, "npv": 0.9737281, "f1_score": 0.8130119, "mcc": 0.8111221, "roc_auc": 0.9806581, "pr_auc": 0.8913402},
        {"model": "XGB", "strategy": "undersampling", "accuracy": 0.9076000, "balanced_accuracy": 0.9175088, "sensitivity": 0.9293785, "specificity": 0.9056391, "precision": 0.4700000, "npv": 0.9930279, "f1_score": 0.6242884, "mcc": 0.6218010, "roc_auc": 0.9802407, "pr_auc": 0.8886144},
        {"model": "XGB", "strategy": "oversampling", "accuracy": 0.9062667, "balanced_accuracy": 0.9145788, "sensitivity": 0.9245359, "specificity": 0.9046218, "precision": 0.4660293, "npv": 0.9925450, "f1_score": 0.6196916, "mcc": 0.6166283, "roc_auc": 0.9806573, "pr_auc": 0.8914832},
        {"model": "XGB", "strategy": "asymmetric", "accuracy": 0.9451000, "balanced_accuracy": 0.9085697, "sensitivity": 0.8648103, "specificity": 0.9523290, "precision": 0.6202605, "npv": 0.9873799, "f1_score": 0.7224001, "mcc": 0.7046467, "roc_auc": 0.9804449, "pr_auc": 0.8899769},
        {"model": "XGB", "strategy": "smote", "accuracy": 0.9733333, "balanced_accuracy": 0.8514321, "sensitivity": 0.7054076, "specificity": 0.9974566, "precision": 0.9614961, "npv": 0.9740969, "f1_score": 0.8137803, "mcc": 0.8109222, "roc_auc": 0.9792410, "pr_auc": 0.8863064},
        {"model": "XGB", "strategy": "avg_probabilities", "accuracy": 0.9618000, "balanced_accuracy": 0.8860909, "sensitivity": 0.7953995, "specificity": 0.9767822, "precision": 0.7551724, "npv": 0.9814896, "f1_score": 0.7747642, "mcc": 0.7542128, "roc_auc": 0.9805146, "pr_auc": 0.8906023},
    ]
    return pd.DataFrame(rows)

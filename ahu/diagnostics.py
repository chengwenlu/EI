"""Export classwise Maxsoft evidence and surrogate-gradient allocations."""

import json

from .constants import CLASSES


def write_frame_diagnostics(handle, result, sample_ids, mask, frame_paths, *, extra_copies=None):
    if handle is None:
        return
    fields = {key: result[key].detach().cpu().tolist() for key in
              ("frame_logits", "gradient_weights", "redundancy_density", "evidence_frame_indices")}
    for row, sample_id in enumerate(sample_ids):
        valid = mask[row].nonzero(as_tuple=True)[0].tolist()
        paths = frame_paths[row]
        if len(valid) != len(paths):
            raise ValueError("Diagnostic paths must correspond to the valid frame positions.")
        path_by_position = dict(zip(valid, paths))
        evidence = fields["evidence_frame_indices"][row]
        record = {"sample_id": sample_id, "classes": list(CLASSES), "valid_frame_positions": valid,
                  "frame_paths": paths, "frame_logits": [fields["frame_logits"][row][i] for i in valid],
                  "surrogate_gradient_weights": [fields["gradient_weights"][row][i] for i in valid],
                  "redundancy_density": [fields["redundancy_density"][row][i] for i in valid],
                  "evidence_frame_positions": evidence, "evidence_frame_paths": [path_by_position[i] for i in evidence]}
        if extra_copies is not None:
            record["extra_copies"] = extra_copies
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

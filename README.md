# WAR-CRAFT: Core Components

**The complete code will be made publicly available upon acceptance.**

## Files

- `prompts/set_aware_role_writer.py`: Role Writer prompt.
- `prompts/joint_requirement_audit.py`: Joint Requirement Auditor prompt.
- `resolver/common.py`: Resolver input encoding, action space, and eligibility masks.
- `resolver/build_training_data.py`: Multi-positive supervision, `<NO_ADD>` examples, and catalog anchors.
- `resolver/train.py`: Resolver fine-tuning with LoRA.
- `resolver/inference.py`: Resolver and LoRA loading, action masking, and API selection.
- `prompts/commit_verifier.py`: Commit Verifier prompt.
- `evaluation/functional_role_judge.py`: Rubric for scoring functional roles.




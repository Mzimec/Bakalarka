"""Stage the cumulative C13–C23 mana and cost-reduction laboratory."""
from run_catalog_trigger_batch import BatchPlan, main

C23_PLAN = BatchPlan("C23", ("core_lab_01", "core_lab_02", "core_lab_03", "event_lab_01",
                            "token_lab_01", "death_lab_01", "permanent_lab_01", "continuous_lab_01"),
                     "mana_lab_01", 334, 365, 368, "artifacts/catalog-22/manifest.json",
                     require_subtype_parity=True, require_model_compatibility=True)

if __name__ == "__main__":
    raise SystemExit(main(C23_PLAN))

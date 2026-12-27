"""Stage the cumulative C13–C22 continuous and creature-group laboratory."""
from run_catalog_trigger_batch import BatchPlan, main

C22_PLAN = BatchPlan("C22", ("core_lab_01", "core_lab_02", "core_lab_03", "event_lab_01",
                            "token_lab_01", "death_lab_01", "permanent_lab_01"),
                     "continuous_lab_01", 303, 334, 291, "artifacts/catalog-21/manifest.json",
                     require_subtype_parity=True)

if __name__ == "__main__":
    raise SystemExit(main(C22_PLAN))

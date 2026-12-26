"""Stage the cumulative C13–C19 token, cost, and trigger laboratory."""
from run_catalog_trigger_batch import BatchPlan, main

C19_PLAN = BatchPlan("C19", ("core_lab_01", "core_lab_02", "core_lab_03", "event_lab_01"),
                     "token_lab_01", 247, 261, 188, "artifacts/catalog-18/manifest.json")

if __name__ == "__main__":
    raise SystemExit(main(C19_PLAN))

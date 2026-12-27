"""Stage the cumulative C13–C21 permanent, targeting and sacrifice laboratory."""
from run_catalog_trigger_batch import BatchPlan, main

C21_PLAN = BatchPlan("C21", ("core_lab_01", "core_lab_02", "core_lab_03", "event_lab_01",
                            "token_lab_01", "death_lab_01"),
                     "permanent_lab_01", 277, 303, 253, "artifacts/catalog-20/manifest.json",
                     require_subtype_parity=True)

if __name__ == "__main__":
    raise SystemExit(main(C21_PLAN))

"""Stage the cumulative C13–C20 death-event and sacrifice-cost laboratory."""
from run_catalog_trigger_batch import BatchPlan, main

C20_PLAN = BatchPlan("C20", ("core_lab_01", "core_lab_02", "core_lab_03", "event_lab_01", "token_lab_01"),
                     "death_lab_01", 261, 277, 216, "artifacts/catalog-19/manifest.json",
                     require_subtype_parity=True)

if __name__ == "__main__":
    raise SystemExit(main(C20_PLAN))

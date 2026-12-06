#!/usr/bin/env python3
"""Create the human-review worksheet for P1.08 qualitative panels."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/p1_08_qualitative"


def main() -> None:
    rendered = pd.read_csv(OUT / "rendered_panels.csv")
    sheet = rendered.assign(
        review_status="unreviewed",
        primary_tag="",
        secondary_tag="",
        reviewer="",
        notes="",
    )
    sheet.to_csv(OUT / "audit_tag_sheet.csv", index=False)
    (OUT / "TAGGING_INSTRUCTIONS.md").write_text(
        "# P1.08 qualitative audit\n\n"
        "Review each panel once. Choose one primary tag and optionally one secondary tag from: "
        "`unchanged_real_lesion`, `off_target_mask`, `truncated`, `followed_decoy`, "
        "`oversegmented`, `empty`, `other`. Set `review_status` to `reviewed`. "
        "These tags illustrate mechanisms; they must not be used as population-rate estimates.\n"
    )
    print(f"P1.08 tag worksheet -> {OUT / 'audit_tag_sheet.csv'} ({len(sheet)} panels)")


if __name__ == "__main__":
    main()

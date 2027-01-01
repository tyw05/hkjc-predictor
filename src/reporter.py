"""Reporting utilities: CJK-aware CLI table, JSON/CSV exporters, and Gemini review prompt generator."""

from __future__ import annotations

import csv
import json
import unicodedata
from pathlib import Path

from src.models import Prediction


def _display_width(text: str) -> int:
    """Compute monospace display width accounting for East Asian wide characters."""
    width = 0
    for ch in text:
        if unicodedata.east_asian_width(ch) in {"F", "W"}:
            width += 2
        else:
            width += 1
    return width


def _pad(text: str, target_width: int, align: str = "left") -> str:
    """Pad string to target display width supporting CJK characters."""
    diff = max(0, target_width - _display_width(text))
    if align == "right":
        return (" " * diff) + text
    if align == "center":
        left = diff // 2
        right = diff - left
        return (" " * left) + text + (" " * right)
    return text + (" " * diff)


def format_cli_table(prediction: Prediction) -> str:
    """Render a readable terminal report and ranked table for a race prediction."""
    lines: list[str] = []
    header_bar = "=" * 96
    lines.append(header_bar)
    lines.append(
        f"HKJC 賽事分析報告 | {prediction.race_id} | {prediction.race_date} | "
        f"{prediction.venue} {prediction.distance_m}m"
    )
    lines.append(
        f"策略: {prediction.strategy.upper()} | 本金: HK${prediction.bankroll_hkd:,.0f} | "
        f"凱利系數: {prediction.kelly_multiplier:.2f} | "
        f"Overround: {prediction.market_overround:.4f} (抽水 {prediction.takeout_pct:.2f}%)"
    )
    lines.append(
        f"有效馬匹: {prediction.active_runner_count} 匹 | 已過濾: {prediction.excluded_runner_count} 匹 | "
        f"初出馬: {prediction.debut_runner_count} 匹 | 模式: {prediction.model_mode}"
    )
    lines.append(
        f"信心評級: {prediction.confidence_tier} | 實戰建議: {prediction.action_signal} | "
        f"首兩名勝率差: +{prediction.top_prob_margin_pct:.2f}%"
    )
    if prediction.skip_reasons:
        lines.append(f"風險提示: {'；'.join(prediction.skip_reasons)}")
    lines.append(header_bar)

    if not prediction.runners:
        lines.append("（無有效出賽馬匹可供分析）")
        lines.append(header_bar)
        return "\n".join(lines)

    if prediction.best_pick is not None:
        bp = prediction.best_pick
        move_str = f"{bp.odds_movement_pct:+.1f}%" if bp.odds_movement_pct is not None else "N/A"
        lines.append(
            f"★ 最佳挑選 ({prediction.strategy.upper()}): #{bp.horse_no} {bp.horse_name} "
            f"| 賠率 {bp.win_odds:.2f} ({bp.movement_tag}, {move_str}) "
            f"| 模型勝率 {bp.model_prob * 100:.2f}% vs 去水 {bp.fair_market_prob * 100:.2f}% "
            f"| EV {bp.ev_pct:+.2f}% | 建議注碼 HK${bp.kelly_stake_hkd:,}"
        )
        lines.append(f"  理由: {bp.reason}")
        lines.append("-" * 96)

    columns = [
        ("No", 4, "right"),
        ("馬名", 14, "left"),
        ("檔", 3, "right"),
        ("磅", 4, "right"),
        ("賠率", 6, "right"),
        ("異動", 9, "right"),
        ("標籤", 8, "center"),
        ("去水%", 7, "right"),
        ("模型%", 7, "right"),
        ("優勢%", 7, "right"),
        ("EV%", 8, "right"),
        ("凱利(HK$)", 10, "right"),
    ]

    header_row = " ".join(_pad(title, width, align) for title, width, align in columns)
    lines.append(header_row)
    lines.append("-" * 96)

    for r in prediction.runners:
        move_str = f"{r.odds_movement_pct:+.1f}%" if r.odds_movement_pct is not None else "-"
        values = [
            str(r.horse_no),
            r.horse_name,
            str(r.draw),
            str(r.weight_lbs),
            f"{r.win_odds:.2f}",
            move_str,
            r.movement_tag,
            f"{r.fair_market_prob * 100:.2f}%",
            f"{r.model_prob * 100:.2f}%",
            f"{r.edge_pct:+.2f}%",
            f"{r.ev_pct:+.2f}%",
            f"{r.kelly_stake_hkd:,}",
        ]
        row_str = " ".join(
            _pad(val, width, align) for val, (_, width, align) in zip(values, columns)
        )
        lines.append(row_str)

    lines.append(header_bar)
    return "\n".join(lines)


def export_json(prediction: Prediction, output_path: str | Path) -> Path:
    """Export race prediction as formatted UTF-8 JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(prediction.model_dump(mode="json"), handle, ensure_ascii=False, indent=2)
    return path


def export_csv(prediction: Prediction, output_path: str | Path) -> Path:
    """Export ranked runner predictions as a UTF-8-SIG CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "race_id",
        "race_date",
        "venue",
        "distance_m",
        "strategy",
        "horse_no",
        "horse_name",
        "jockey_trainer",
        "draw",
        "weight_lbs",
        "form_score",
        "jt_score",
        "win_odds",
        "open_odds",
        "place_odds",
        "fair_market_prob",
        "model_prob",
        "edge_pct",
        "ev_pct",
        "kelly_fraction",
        "kelly_stake_hkd",
        "odds_movement_pct",
        "movement_tag",
        "reason",
    ]

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in prediction.runners:
            row = r.model_dump(mode="json")
            row.update(
                {
                    "race_id": prediction.race_id,
                    "race_date": prediction.race_date,
                    "venue": prediction.venue,
                    "distance_m": prediction.distance_m,
                    "strategy": prediction.strategy,
                }
            )
            writer.writerow(row)

    return path


def build_gemini_prompt(prediction: Prediction, top_n: int = 5) -> str:
    """Generate a compact structured prompt ready to paste into Gemini for cross-checking."""
    steamers = [f"#{r.horse_no} {r.horse_name} ({r.odds_movement_pct:+.1f}%)" for r in prediction.runners if r.movement_tag == "steamer" and r.odds_movement_pct is not None]
    drifters = [f"#{r.horse_no} {r.horse_name} ({r.odds_movement_pct:+.1f}%)" for r in prediction.runners if r.movement_tag == "drifter" and r.odds_movement_pct is not None]

    lines: list[str] = [
        "請幫我以香港賽馬數據分析師角度複核以下量化模型結果，並指出潛在盲點（例如步速、場地偏利、檔位偏差或臨場熱錢異動風險）：",
        "",
        f"【賽事資料】{prediction.race_id} | {prediction.race_date} | {prediction.venue} {prediction.distance_m}m",
        f"【市場結構】Overround: {prediction.market_overround:.4f} | 估算抽水: {prediction.takeout_pct:.2f}% | 有效馬匹: {prediction.active_runner_count} 匹（初出 {prediction.debut_runner_count} 匹）",
        f"【選馬策略】{prediction.strategy.upper()} ({prediction.model_mode}) | 信心評級: {prediction.confidence_tier} | 建議: {prediction.action_signal} | 首兩名勝率差: +{prediction.top_prob_margin_pct:.2f}%",
        "",
    ]

    if prediction.best_pick is not None:
        bp = prediction.best_pick
        lines.append(
            f"【模型首選】#{bp.horse_no} {bp.horse_name}（{bp.jockey_trainer}）"
            f"| 賠率 {bp.win_odds:.2f} | 去水勝率 {bp.fair_market_prob * 100:.2f}% vs 模型勝率 {bp.model_prob * 100:.2f}% "
            f"| Edge {bp.edge_pct:+.2f}% | EV {bp.ev_pct:+.2f}% | 建議注碼 HK${bp.kelly_stake_hkd:,}"
        )
        lines.append("")

    lines.append(f"【前 {min(top_n, len(prediction.runners))} 名候選馬匹】")
    for rank, r in enumerate(prediction.runners[:top_n], start=1):
        move = f"{r.odds_movement_pct:+.1f}%" if r.odds_movement_pct is not None else "N/A"
        lines.append(
            f"{rank}. #{r.horse_no} {r.horse_name} ({r.jockey_trainer}, 檔{r.draw}, {r.weight_lbs}磅) | "
            f"賠率 {r.win_odds:.2f} [{r.movement_tag}, {move}] | "
            f"去水 {r.fair_market_prob * 100:.2f}% / 模型 {r.model_prob * 100:.2f}% | "
            f"EV {r.ev_pct:+.2f}% | 凱利 HK${r.kelly_stake_hkd:,}"
        )

    lines.append("")
    lines.append(f"【落飛熱錢 Steamer】{', '.join(steamers) if steamers else '無'}")
    lines.append(f"【升賠轉冷 Drifter】{', '.join(drifters) if drifters else '無'}")
    lines.append("")
    lines.append("請回答：")
    lines.append("1. 模型首選是否存在明顯過度樂觀或賠率陷阱？")
    lines.append("2. 若結合連贏/位置Q思路，前五名中哪 2-3 匹最值得配搭？")
    lines.append("3. 針對以上 Steamer / Drifter 異動，應否調整分數凱利注碼？")

    return "\n".join(lines)


def _format_race_horses_block(
    prediction: Prediction,
    stake_hkd: float = 10.0,
    top_k: int = 2,
) -> list[str]:
    """Format primary and secondary contender lines for a single race."""
    lines: list[str] = []
    if prediction.best_pick is None or not prediction.runners:
        lines.append(f"  {prediction.race_id}（{prediction.venue} {prediction.distance_m}m）：暫無有效出賽馬匹。")
        return lines

    bp = prediction.best_pick
    recommended_pool = "位置 (Place)" if bp.win_odds >= 3.5 else "獨贏 (Win) / 位置 (Place)"
    place_odds_str = f" / 位置 {bp.place_odds:.2f}" if bp.place_odds is not None else ""
    lines.append(
        f"▶ {prediction.race_id} | {prediction.venue} {prediction.distance_m}m | "
        f"評級: {prediction.action_signal} ({prediction.confidence_tier}, 勝率差 +{prediction.top_prob_margin_pct:.2f}%)"
    )
    lines.append(
        f"  ★ 首選：#{bp.horse_no} {bp.horse_name}（{bp.jockey_trainer}，{bp.draw}檔）| "
        f"獨贏 {bp.win_odds:.2f}{place_odds_str} | 去水 {bp.fair_market_prob * 100:.1f}% / 模型 {bp.model_prob * 100:.1f}% | "
        f"建議：{recommended_pool} HK${stake_hkd:,.0f}"
    )

    # Secondary / backup contenders (ranked by model_prob, excluding best_pick)
    backups = [r for r in prediction.runners if r.horse_no != bp.horse_no][: max(0, top_k - 1)]
    for idx, runner in enumerate(backups, start=2):
        b_place = f" / 位置 {runner.place_odds:.2f}" if runner.place_odds is not None else ""
        tag_note = f" [{runner.movement_tag}]" if runner.movement_tag != "stable" else ""
        lines.append(
            f"  • 副選/配腳 #{idx}：#{runner.horse_no} {runner.horse_name}（{runner.jockey_trainer}，{runner.draw}檔）| "
            f"獨贏 {runner.win_odds:.2f}{b_place}{tag_note} | 去水 {runner.fair_market_prob * 100:.1f}% / 模型 {runner.model_prob * 100:.1f}%"
        )

    if prediction.skip_reasons:
        lines.append(f"  ⚠ 風險提示：{'；'.join(prediction.skip_reasons)}")
    return lines


def build_notification_summary(
    prediction: Prediction,
    sim_win_rate_pct: float,
    sim_place_rate_pct: float,
    sim_max_losing_streak: int,
    stake_hkd: float = 10.0,
    top_k: int = 2,
) -> str:
    """Format a compact race-day notification message with multiple horses and simulation win/place rates."""
    lines = [
        f"【HKJC 賽前提醒】{prediction.race_id} | {prediction.race_date} | {prediction.venue} {prediction.distance_m}m",
    ]
    lines.extend(_format_race_horses_block(prediction, stake_hkd=stake_hkd, top_k=top_k))
    lines.append(
        f"• 模擬估算勝率 (Simulation)：獨贏 {sim_win_rate_pct:.1f}% | 位置 {sim_place_rate_pct:.1f}%（最長連輸 {sim_max_losing_streak} 場）"
    )
    lines.append("• 備註：以上屬統計模擬參考，請量力而為。")
    return "\n".join(lines)


def build_meeting_notification_summary(
    predictions: list[Prediction],
    sim_win_rate_pct: float,
    sim_place_rate_pct: float,
    sim_max_losing_streak: int,
    stake_hkd: float = 10.0,
    top_k: int = 2,
) -> str:
    """Format a full-meeting notification listing all BET races (with multiple horses each) and simulation rates."""
    if not predictions:
        return "【HKJC 賽前提醒】暫無賽事數據。"

    first = predictions[0]
    bet_races = [p for p in predictions if p.action_signal == "BET" and p.best_pick is not None]
    bet_races.sort(key=lambda p: p.top_prob_margin_pct, reverse=True)

    lines = [
        f"【HKJC 賽前提醒｜全場總覽】{first.race_date} | {first.venue}（共 {len(predictions)} 場）",
    ]

    if bet_races:
        bet_ids = ", ".join(p.race_id for p in bet_races)
        lines.append(f"• 高信心 BET 場次：共 {len(bet_races)} 場（{bet_ids}）")
        lines.append("-" * 88)
        for pred in bet_races:
            lines.extend(_format_race_horses_block(pred, stake_hkd=stake_hkd, top_k=top_k))
            lines.append("")
    else:
        watch_races = [p for p in predictions if p.best_pick is not None]
        watch_races.sort(key=lambda p: p.top_prob_margin_pct, reverse=True)
        lines.append("• 今次未有完全符合 BET 高信心場次，建議觀望（以下列出最接近嘅 WATCH 候選）：")
        lines.append("-" * 88)
        for pred in watch_races[:3]:
            lines.extend(_format_race_horses_block(pred, stake_hkd=stake_hkd, top_k=top_k))
            lines.append("")

    lines.append("-" * 88)
    lines.append(
        f"• 模擬估算勝率 (Simulation)：獨贏 {sim_win_rate_pct:.1f}% | 位置 {sim_place_rate_pct:.1f}%（最長連輸 {sim_max_losing_streak} 場）"
    )
    lines.append("• 備註：以上屬統計模擬參考，請量力而為。")
    return "\n".join(lines)

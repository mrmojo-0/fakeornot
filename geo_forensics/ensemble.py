from __future__ import annotations

from math import prod
from statistics import mean, median
from typing import Any

from geo_forensics.config import GEOMETRY_MODULES
from geo_forensics.labels import compute_confidence, threshold_label


MODULE_EXPLANATIONS = {
    "prequalifier": "Общий визуальный AI-детектор",
    "vanishing_point": "Сходимость линий в точку схода",
    "line_segment": "Геометрия прямых линий",
    "perspective_fields": "Геометрия перспективы",
    "lighting_geometry": "Геометрия окна и света",
    "object_shadow": "Связь объекта и тени",
}


def combine_module_results(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    available = [
        (name, result, score)
        for name, result in results.items()
        if name in GEOMETRY_MODULES and (score := effective_fake_probability(name, result)) is not None
    ]
    if not available:
        explanation = build_explanation(results)
        return {
            "fake_probability": None,
            "real_probability": None,
            "label": "unavailable",
            "confidence": "none",
            "method": "median_available_forensic_modules",
            "available_modules": [],
            "explanation": explanation,
            "user_verdict": build_user_verdict(results, None, "none", explanation),
        }

    scores = [float(score) for _name, _result, score in available]
    # For forensics, one strong artifact raises risk, but weak signals should
    # not turn into a huge percentage just because several modules are present.
    raw_fake_probability = float(1.0 - prod(1.0 - score for score in scores))
    fake_probability = calibrate_fake_probability(raw_fake_probability, available)
    real_probability = 1.0 - fake_probability
    score_range = max(scores) - min(scores)
    confidence = compute_confidence(fake_probability, len(available))
    if len(available) >= 3 and score_range >= 0.55 and confidence in {"high", "medium"}:
        confidence = "low"
    explanation = build_explanation(results)
    if len(available) >= 3 and score_range >= 0.55:
        explanation.append("Проверки сильно спорят; итог считается как общий риск, а не как доказательство реальности по одному нормальному сигналу.")
    return {
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "label": threshold_label(fake_probability),
        "confidence": confidence,
        "method": "forensic_risk_union",
        "raw_union_fake_probability": raw_fake_probability,
        "mean_fake_probability": float(mean(scores)),
        "median_fake_probability": float(median(scores)),
        "score_range": float(score_range),
        "available_modules": [name for name, _result, _score in available],
        "explanation": explanation,
        "user_verdict": build_user_verdict(results, fake_probability, confidence, explanation),
}


def calibrate_fake_probability(raw_probability: float, available: list[tuple[str, dict[str, Any], float]]) -> float:
    evidence = [{"status": result_status(name, result), "score": float(score)} for name, result, score in available]
    ai_count = sum(1 for item in evidence if item["status"] == "ai")
    real_count = sum(1 for item in evidence if item["status"] == "real")
    weak_ai_count = sum(1 for item in evidence if item["status"] == "uncertain" and item["score"] >= 0.55)
    if ai_count == 1 and weak_ai_count <= 1 and real_count >= 2:
        return min(raw_probability, 0.74)
    if ai_count == 1 and real_count >= 1:
        return min(raw_probability, 0.82)
    return raw_probability


def build_explanation(results: dict[str, dict[str, Any]]) -> list[str]:
    explanation: list[str] = []
    for name in GEOMETRY_MODULES:
        result = results.get(name)
        if not result:
            continue
        if result.get("status") == "not_requested":
            continue
        if not result.get("available") and effective_fake_probability(name, result) is None:
            status = result.get("status", "unavailable")
            if status != "not_requested":
                if name == "vanishing_point" and status == "insufficient_structural_geometry":
                    summary = result.get("feature_summary") or {}
                    if summary.get("nonphotographic_diagram_scene"):
                        explanation.append(
                            "Сходимость линий в точку схода не засчитана: вход похож на слайд/схему, поэтому нарисованные стрелки и рамки не использовались как геометрия сцены."
                        )
                        continue
                    context_count = int(summary.get("context_room_lines") or 0)
                    if context_count >= 3:
                        explanation.append(context_vp_short_explanation(summary))
                    else:
                        explanation.append(
                            "Сходимость линий в точку схода не засчитана: нет достаточного числа жестких прямых сцены."
                        )
                else:
                    explanation.append(f"{MODULE_EXPLANATIONS.get(name, name)} недоступна: {status}.")
            continue
        p = effective_fake_probability(name, result)
        if p is None:
            continue
        cue = MODULE_EXPLANATIONS.get(name, name)
        if p >= 0.70:
            explanation.append(f"{cue} склоняется к AI/fake.")
        elif p <= 0.30:
            explanation.append(f"{cue} выглядит физически согласованной.")
        else:
            explanation.append(f"{cue} не дала уверенного сигнала.")
    return explanation


def build_user_verdict(
    results: dict[str, dict[str, Any]],
    fake_probability: float | None,
    confidence: str,
    explanation: list[str],
) -> dict[str, Any]:
    evidence = build_evidence(results)
    available = [item for item in evidence if item["status"] != "unavailable"]
    unavailable = [item for item in evidence if item["status"] == "unavailable"]
    ai_count = sum(1 for item in available if item["status"] == "ai")
    real_count = sum(1 for item in available if item["status"] == "real")
    uncertain_count = sum(1 for item in available if item["status"] == "uncertain")
    weak_ai_count = sum(1 for item in available if is_weak_ai_evidence(item))
    total = len(available)

    if fake_probability is None or total == 0:
        status = "unavailable"
        title = "Недостаточно данных"
        summary = "Ни одна проверка не дала пригодный результат."
    elif ai_count and fake_probability >= 0.70:
        status = "likely_fake"
        title = "Вероятно AI-фейк"
        if weak_ai_count:
            summary = f"Явных AI-сигналов: {ai_count} из {total}; слабых подозрительных сигналов: {weak_ai_count}."
        else:
            summary = f"{ai_count} из {total} проверок дали признак синтетической картинки."
    elif real_count > ai_count and fake_probability <= 0.45:
        status = "likely_real"
        title = "Вероятно настоящее фото"
        summary = f"{real_count} из {total} проверок выглядят физически согласованными."
    else:
        status = "uncertain"
        title = "Неоднозначно"
        summary = "Проверки слишком сильно спорят между собой для уверенного автоматического решения."

    if total >= 2 and ai_count and real_count:
        summary += " Часть сигналов спорит с остальными, поэтому это повод смотреть аргументы, а не только процент."

    primary_reasons = [item["plain_language"] for item in evidence if item["status"] == "ai" or is_weak_ai_evidence(item)]
    counter_evidence = [item["plain_language"] for item in evidence if item["status"] == "real"]
    review_notes = [
        item["plain_language"]
        for item in evidence
        if item["status"] in {"uncertain", "unavailable"} and not is_weak_ai_evidence(item)
    ]

    return {
        "status": status,
        "title": title,
        "summary": summary,
        "fake_probability": fake_probability,
        "confidence": confidence,
        "evidence_counts": {
            "ai": ai_count,
            "real": real_count,
            "uncertain": uncertain_count,
            "weak_ai": weak_ai_count,
            "available": total,
        },
        "primary_reasons": primary_reasons,
        "counter_evidence": counter_evidence,
        "review_notes": review_notes,
        "evidence": evidence,
        "technical_summary": explanation,
    }


def is_weak_ai_evidence(item: dict[str, Any]) -> bool:
    score = item.get("score")
    if item.get("module") == "object_shadow" and item.get("mask_quality") == "heuristic":
        return False
    return item.get("status") == "uncertain" and score is not None and float(score) >= 0.55


def build_evidence(results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name in GEOMETRY_MODULES:
        result = results.get(name)
        if not result:
            continue
        if result.get("status") == "not_requested":
            continue
        p = effective_fake_probability(name, result)
        status = result_status(name, result)
        items.append(
            {
                "module": name,
                "title": evidence_title(name),
                "status": status,
                "raw_status": result.get("status"),
                "score": p,
                "mask_quality": (result.get("feature_summary") or {}).get("mask_quality"),
                "plain_language": plain_language_evidence(name, status, result),
                "details": evidence_details(name, result),
                "overlays": result.get("overlay_urls") or [],
            }
        )
    return items


def result_status(name: str, result: dict[str, Any]) -> str:
    p = effective_fake_probability(name, result)
    if p is None:
        return "unavailable"
    if name == "object_shadow" and (result.get("feature_summary") or {}).get("mask_quality") == "heuristic":
        if p >= 0.85:
            return "ai"
        return "uncertain"
    if name == "prequalifier":
        if p >= 0.60:
            return "ai"
        if p <= 0.35:
            return "real"
        return "uncertain"
    if p >= 0.70:
        return "ai"
    if p <= 0.30:
        return "real"
    return "uncertain"


def effective_fake_probability(name: str, result: dict[str, Any]) -> float | None:
    if result.get("available") and result.get("fake_probability") is not None:
        return float(result["fake_probability"])
    if name == "vanishing_point" and result.get("status") == "insufficient_structural_geometry":
        summary = result.get("feature_summary") or {}
        if summary.get("context_vp_status") == "weak_convergence":
            value = summary.get("context_vp_fake_probability")
            return float(value) if value is not None else None
    return None


def evidence_title(name: str) -> str:
    return {
        "prequalifier": "Общий AI-детектор",
        "vanishing_point": "Точка схода линий",
        "line_segment": "Геометрия линий сцены",
        "perspective_fields": "Перспектива камеры",
        "lighting_geometry": "Согласованность окна и света",
        "object_shadow": "Связь объекта и тени",
    }.get(name, name)


def context_vp_short_explanation(summary: dict[str, Any]) -> str:
    count = int(summary.get("context_vp_line_count") or summary.get("context_room_lines") or 0)
    status = summary.get("context_vp_status")
    inliers = int(summary.get("context_vp_inlier_lines") or 0)
    outliers = int(summary.get("context_vp_outlier_lines") or max(0, count - inliers))
    agreement = summary.get("context_vp_weighted_agreement")
    if status == "partial_convergence" and inliers:
        return (
            f"Сходимость линий в точку схода не засчитана как сильное доказательство: "
            f"{inliers} из {count} найденных линий примерно сходятся в одну точку, "
            f"но {outliers} линий это не подтверждают."
        )
    if status == "coherent" and inliers:
        return (
            f"Найдены линии комнаты/предметов: {count}; {inliers} из них согласуются с одной точкой схода. "
            "Сигнал показан как контекст, но линий всё ещё мало для строгого зачёта."
        )
    if status == "single_direction":
        return (
            f"Найдены линии комнаты/предметов: {count}, но они в основном одного направления. "
            "По такой группе нельзя честно проверить единую точку схода."
        )
    if status == "weak_convergence" and agreement is not None:
        return (
            f"Найдены линии комнаты/предметов: {count}, но они не дают одной устойчивой точки схода "
            f"(согласие около {float(agreement) * 100:.0f}%)."
        )
    return f"Сходимость линий в точку схода не засчитана: найдено линий комнаты/предметов: {count}, этого мало для строгого вывода."


def context_vp_plain_language(summary: dict[str, Any]) -> str:
    count = int(summary.get("context_vp_line_count") or summary.get("context_room_lines") or 0)
    status = summary.get("context_vp_status")
    inliers = int(summary.get("context_vp_inlier_lines") or 0)
    outliers = int(summary.get("context_vp_outlier_lines") or max(0, count - inliers))
    agreement = summary.get("context_vp_weighted_agreement")
    vp_xy = summary.get("context_vp_xy")
    point_text = f" к ориентировочной точке {vp_xy}" if vp_xy else ""
    if status == "partial_convergence" and inliers:
        return (
            f"Найдены линии комнаты: {count}. {inliers} из {count} линий сходятся{point_text}; "
            f"остальные не подтверждают эту точку: {outliers}. Поэтому это показано как слабый контекст, а не как строгий вывод."
        )
    if status == "coherent" and inliers:
        return (
            f"Найдены линии комнаты: {count}. {inliers} из {count} линий сходятся{point_text}; "
            "сигнал выглядит согласованным, но линий мало для уверенного автоматического зачёта."
        )
    if status == "single_direction":
        return (
            f"Найдены линии комнаты: {count}, но они почти одного направления. "
            "Такую группу можно показать на фото, но нельзя использовать для проверки одной точки схода."
        )
    if status == "weak_convergence" and agreement is not None:
        return (
            f"Найдены линии комнаты: {count}, но они плохо собираются в одну точку "
            f"(согласие около {float(agreement) * 100:.0f}%). Это подозрительный контекст, но пока не сильное доказательство."
        )
    return f"Найдены линии комнаты/предметов: {count}. Они показаны на фото, но их мало для строгой проверки точки схода. Волосы, ткань, тела и мягкие контуры не используются как доказательство."


def plain_language_evidence(name: str, status: str, result: dict[str, Any]) -> str:
    if status == "unavailable":
        if name == "vanishing_point":
            if result.get("status") == "insufficient_structural_geometry":
                summary = result.get("feature_summary") or {}
                if summary.get("nonphotographic_diagram_scene"):
                    return "Точка схода не проверялась: вход похож на слайд/схему, поэтому нарисованные стрелки, рамки и подписи не считаются линиями комнаты."
                context_count = int(summary.get("context_room_lines") or 0)
                if context_count >= 3:
                    return context_vp_plain_language(summary)
                if summary.get("light_shadow_evidence_quality") in {"strong", "single_strong"}:
                    count = int(summary.get("overlay_light_shadow_lines") or 0)
                    support = summary.get("overlay_light_shadow_median_support")
                    luminance = summary.get("overlay_light_shadow_median_luminance_delta")
                    quality_text = ""
                    if support is not None and luminance is not None:
                        quality_text = f" Поддержка линии около {float(support) * 100:.0f}%, перепад яркости около {float(luminance):.0f}."
                    return (
                        "Точка схода не проверялась: нет достаточного числа жестких прямых комнаты. "
                        f"Но найдены сильные границы света/тени: {count}; они показаны голубым цветом как физический cue, а не как перспектива комнаты."
                        f"{quality_text}"
                    )
                if int(summary.get("suppressed_context_room_lines") or 0) > 0:
                    return "Точка схода не проверялась: одиночная найденная линия комнаты скрыта, потому что одна линия не доказывает перспективную геометрию."
                return "Точка схода не проверялась: нет достаточного числа жестких прямых сцены. Складки ткани, волосы, тела и мягкие контуры не считаются перспективной геометрией."
            return "Точка схода не проверялась: не найден устойчивый набор перспективных прямых."
        if name == "object_shadow":
            if result.get("status") == "low_quality_masks":
                return "SSISv2 нашел объект и тень, но auto-mask получился слишком грубым для надежной проверки связи объекта и тени."
            return "Связь объекта и тени не проверялась: SSISv2 не смог получить auto-mask, либо нужны ручные маски объекта и тени."
        return f"{evidence_title(name)} недоступна для этого изображения."

    if name == "prequalifier":
        p = result.get("fake_probability")
        if status == "ai":
            if p is not None:
                return f"Дополнительная baseline-модель тоже поддерживает версию AI: p(fake) около {float(p) * 100:.0f}%."
            return "Дополнительная baseline-модель тоже поддерживает версию AI."
        if status == "real":
            return "Общий визуальный детектор не видит сильных признаков AI-генерации."
        return "Общий визуальный детектор заметил подозрительные признаки, но без высокой уверенности."

    if name == "line_segment":
        if status == "ai":
            return "Прямые края, контуры и их распределение выглядят синтетически или внутренне необычно."
        if status == "real":
            return "Прямые края и контуры выглядят нормально."
        if result.get("fake_probability") is not None and float(result["fake_probability"]) >= 0.55:
            return "Прямые контуры дают слабый подозрительный сигнал, но сами по себе не доказывают генерацию."
        return "Геометрия прямых контуров не дала уверенного сигнала."

    if name == "vanishing_point":
        summary = result.get("feature_summary") or {}
        if result.get("status") == "insufficient_structural_geometry" and summary.get("context_vp_status") == "weak_convergence":
            return context_vp_plain_language(summary)
        ratio = summary.get("weighted_inlier_ratio")
        error = summary.get("median_line_error_fraction")
        if status == "ai":
            light_quality = summary.get("light_shadow_evidence_quality")
            light_clause = ""
            if light_quality in {"strong", "single_strong"}:
                light_count = int(summary.get("overlay_light_shadow_lines") or 0)
                light_clause = f" Дополнительно найдены сильные границы света/тени: {light_count}."
            if ratio is not None:
                return f"Линии комнаты, потолка, стен или дверей плохо сходятся в одну точку: согласовано только около {float(ratio) * 100:.0f}%.{light_clause}"
            return f"Линии комнаты, потолка, стен или дверей не сходятся в одну устойчивую точку.{light_clause}"
        if status == "real":
            if ratio is not None and error is not None:
                return f"Структурные линии сходятся в устойчивую точку схода: согласованных линий около {float(ratio) * 100:.0f}%, ошибка около {float(error) * 100:.1f}% диагонали."
            return "Структурные линии сходятся в устойчивую точку схода."
        if result.get("fake_probability") is not None and float(result["fake_probability"]) >= 0.55:
            return "Точка схода даёт слабый подозрительный сигнал: видимых жестких линий мало или они не дают достаточно сильного подтверждения реальной перспективы."
        return "Сходимость линий в точку схода не дала уверенного сигнала."

    if name == "perspective_fields":
        if status == "ai":
            return "Оценка перспективы камеры и направления гравитации выглядит несогласованной."
        if status == "real":
            return "Нейромодель перспективы камеры не нашла явного сбоя. Это отдельный сигнал, не проверка линий потолка, стен или дверей."
        if result.get("fake_probability") is not None and float(result["fake_probability"]) >= 0.55:
            return "Перспектива камеры даёт слабый подозрительный сигнал, но без высокой уверенности."
        return "Перспектива камеры не дала уверенного сигнала."

    if name == "lighting_geometry":
        summary = result.get("feature_summary") or {}
        opposite = summary.get("opposite_gradient_fraction")
        if status == "ai":
            if opposite is not None:
                return f"Свет от окна плохо подтверждается градиентами изображения: около {float(opposite) * 100:.0f}% сильных перепадов яркости направлены не туда, куда должны."
            return "Световые и теневые перепады не согласуются с найденным источником света."
        if status == "real":
            return "Световые и теневые перепады в целом согласуются с найденным источником света."
        return "Проверка света не дала уверенного сигнала."

    if name == "object_shadow":
        summary = result.get("feature_summary") or {}
        if summary.get("mask_quality") == "heuristic":
            return "Связь объекта и тени требует ручной проверки: auto-mask был построен эвристически, поэтому не считается сильным доказательством."
        if status == "ai":
            return "Маски объекта и тени имеют подозрительную геометрическую связь."
        if status == "real":
            return "Маски объекта и тени выглядят физически правдоподобно."
        if result.get("fake_probability") is not None and float(result["fake_probability"]) >= 0.55:
            return "Связь объекта и тени даёт слабый подозрительный сигнал, но требует ручной проверки."
        return "Геометрия масок объекта и тени не дала уверенного сигнала."

    return f"{evidence_title(name)} status: {status}."


def evidence_details(name: str, result: dict[str, Any]) -> list[str]:
    summary = result.get("feature_summary") or {}
    details: list[str] = []
    if name == "vanishing_point":
        if result.get("status") == "insufficient_structural_geometry":
            if summary.get("nonphotographic_diagram_scene"):
                details.append("Проверка не засчитана: изображение похоже на схему/слайд, а не на физическую сцену.")
            else:
                details.append("Проверка не засчитана: слишком мало жестких прямых, которые можно честно продлить к точке схода.")
        if "vanishing_point_xy" in summary:
            details.append(f"Точка схода: {summary['vanishing_point_xy']}.")
        if "weighted_inlier_ratio" in summary:
            details.append(f"Доля линий, сходящихся в точку: {summary['weighted_inlier_ratio']:.3f}.")
        if "median_line_error_fraction" in summary:
            details.append(f"Медианная ошибка линий: {summary['median_line_error_fraction']:.3f} диагонали.")
        if "context_vp_status" in summary and summary.get("context_vp_line_count", 0) >= 3:
            details.append(context_vp_short_explanation(summary))
        if "physical_geometry_evidence_quality" in summary:
            details.append(
                "Качество видимого слоя геометрии: "
                f"комната={summary.get('room_evidence_quality', 'none')}, "
                f"свет/тень={summary.get('light_shadow_evidence_quality', 'none')}."
            )
    elif name == "prequalifier":
        if "tensor_shape" in summary:
            details.append(f"Изображение проверено базовой моделью на входе {summary['tensor_shape']}.")
    elif name == "line_segment":
        if "num_lines_detected" in summary:
            details.append(f"Найдено прямых сегментов: {summary['num_lines_detected']}; использовано классификатором: {summary.get('num_lines_used', 'n/a')}.")
    elif name == "lighting_geometry":
        if "estimated_source_center_xy" in summary:
            details.append(f"Оцененный центр яркого источника: {summary['estimated_source_center_xy']}.")
        if "median_gradient_alignment" in summary:
            details.append(f"Медианное согласие градиентов света: {summary['median_gradient_alignment']}.")
        if "opposite_gradient_fraction" in summary:
            details.append(f"Доля противоположных градиентов: {summary['opposite_gradient_fraction']}.")
    elif name == "perspective_fields":
        if "latitude_scale" in summary:
            details.append(f"Масштаб карты широты: {summary['latitude_scale']}.")
    elif name == "object_shadow":
        if "shadow_mask" in summary and "object_mask" in summary:
            extractor = summary.get("mask_extractor") or summary.get("auto_masks") or "manual"
            details.append(f"Маски объекта и тени: {extractor}.")
    return details

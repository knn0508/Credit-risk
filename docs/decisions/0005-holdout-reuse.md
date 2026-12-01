# 0005 — Holdout qaydası (improvement run)
Status: qəbul (Agent 01). Tarix: 2026-12-01.

Holdout (20%, seed 42, 61 503 sətir) baseline `xgb-20261124-a9b6c81` / `xgb-20261125-e5bb45f` üçün artıq bir dəfə açılıb.
Qərar (variant a): eyni holdout yalnız FİNAL namizəd üçün, Agent 05 tərəfindən BİR dəfə açılır; hesabatda
"əvvəllər baseline üçün açılıb" qeydi məcburidir. Seçim (model, feature, param, ensemble, hədd) yalnız train-OOF-da edilir.
Risk: holdout baseline seçimində rol oynamayıb (seçim OOF-da olub), lakin təkrar istifadə mülayim optimizm riski daşıyır.
Alternativ (b, yeni split seed) rədd edildi: baseline-ı yenidən ölçməyi və bütün protokolu dəyişməyi tələb edir.

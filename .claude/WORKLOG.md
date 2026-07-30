# Worklog — edu.pronauns.api.service

Claude Code har bir topshiriqdan keyin bu faylga avtomatik yozadi.

---

## 2026-07-30 01:12 — menda pythonda yozilgan speaking pronouns api service bor lekin u juda

**So'rov**

> menda pythonda yozilgan speaking pronouns api service bor lekin u juda sekin ishlamoqda 4gb ram germaniya serverida 100ms buammo 5-10s vaat olmoqda 1 req uchun qanday qilib tezlashtrish mumkun ? ushbu service vazifasi shu men aytgan vazifani bajaradi buni maximal tezlashtrishimiz lozim

**O'zgargan fayllar (10)**

- `/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad/bench.py` — yaratildi/qayta yozildi
- `/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad/diag.py` — yaratildi/qayta yozildi
- `/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad/verify.py` — yaratildi/qayta yozildi
- `/private/tmp/claude-501/-Users-shukrullo/scratch_trim.py` — yaratildi/qayta yozildi
- `/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad/trim_tune.py` — yaratildi/qayta yozildi
- `app.py` — tahrirlandi
- `bench_pipeline.py` — yaratildi/qayta yozildi
- `/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad/e2e.sh` — yaratildi/qayta yozildi
- `README.md` — tahrirlandi
- `deploy.sh` — tahrirlandi

**Buyruqlar (28)**

```sh
cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad && say -v Samantha -o hell…
cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad && T=1 /Users/shukrullo/De…
.venv/bin/pip -q install phonemizer 2>&1 | tail -2; ls /opt/homebrew/lib/libespeak-ng.dylib /usr/local/lib/libespeak-ng.dylib 2>/dev/null; which espeak espeak-n…
cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad && PHONEMIZER_ESPEAK_LIBRA…
rm -f /private/tmp/claude-501/-Users-shukrullo/scratch_trim.py && echo removed
.venv/bin/pip -q install "fastapi>=0.110" "uvicorn[standard]>=0.29" "python-multipart>=0.0.9" "pydantic>=2.6" 2>&1 | tail -3; .venv/bin/python -c "import app; p…
PHONEMIZER_ESPEAK_LIBRARY=/opt/homebrew/lib/libespeak-ng.dylib .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8077 > /private/tmp/claude-501/-Users…
until curl -s -m 2 http://127.0.0.1:8077/health 2>/dev/null | grep -q '"model_loaded":true'; do sleep 1; done; echo "READY"; curl -s http://127.0.0.1:8077/healt…
cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad && chmod +x e2e.sh && ./e2…
grep -iE "espeak voice|warm-up|Accelerations|Concurrency|Model loaded" /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b…
git stash push app.py -m "perf-work" -q && git stash list | head -2 && echo "--- stashed, app.py now at HEAD ---" && grep -c "phonemize(" app.py
PHONEMIZER_ESPEAK_LIBRARY=/opt/homebrew/lib/libespeak-ng.dylib .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8078 > /private/tmp/claude-501/-Users…
until curl -s -m 2 http://127.0.0.1:8078/health 2>/dev/null | grep -q '"model_loaded":true'; do sleep 1; done; echo "OLD_READY"
cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad && echo "=========== OLD C…
git stash pop && echo "--- restored ---" && git diff --stat
SP=/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad; PHONEMIZER_ESPEAK_LIBRARY…
SP=/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad; TRIM_SILENCE=1 QUANTIZE_I…
for p in 8077 8079; do until curl -s -m 2 http://127.0.0.1:$p/health 2>/dev/null | grep -q '"model_loaded":true'; do sleep 1; done; echo "port $p READY"; done
cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad && echo "===== FIXED, defa…
for id in b337ma8iy b97477n3j; do curl -s -X POST http://127.0.0.1:1 >/dev/null 2>&1; done; pkill -f "uvicorn app:app --host 127.0.0.1 --port 807" ; sleep 2; ec…
until curl -s -m 2 http://127.0.0.1:8081/health 2>/dev/null | grep -q '"ready":true'; do sleep 2; done; echo "FULLY READY"; curl -s http://127.0.0.1:8081/health
git diff app.py
echo "=== /health ==="; curl -s http://127.0.0.1:8081/health; echo; echo; cd /private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/…
PHONEMIZER_ESPEAK_LIBRARY=/opt/homebrew/lib/libespeak-ng.dylib .venv/bin/python bench_pipeline.py 2>&1 | grep -viE "^\s*(warn|futurew)|Loading weights|it/s\]|to…
SP=/private/tmp/claude-501/-Users-shukrullo-Desktop-sevenedu-edu-pronauns-api-service/9a587b0b-5a2b-4358-b66d-97a9a2391314/scratchpad; HF_HUB_OFFLINE=1 PHONEMIZ…
# … yana 3 ta
```

**Natija**

Muhit tayyor. Endi real o'lchov qilaman — macOS `say` bilan haqiqiy nutq yasab.

Muhim natija: model o'zi sekin emas (178ms). Demak muammo boshqa joyda. Chuqurroq o'lchayman.

Muhim topilma: `phonemize()` har chaqirilganda espeak backendni **qaytadan yaratadi — 2.1 sekund**. Reused backend esa 0.0ms. Buni tasdiqlayman.

Trimming juda agressiv edi — `/h/` tovushini yeb yubordi. Konservativ sozlama bilan sinab ko'raman.

Aniqlik to'liq. Endi tuzatishlarni yozaman.

Endi asosiy tuzatish — espeak backendini qayta ishlatish:

Endi thread/concurrency sozlamalari va qo'shimcha tezlashtirish kalitlari:

Endi sukunatni kesish funksiyasi va uni audio quvuriga ulash:

Endi startup — kvantlash, warmup va espeak prewarm:

Kod tuzatildi. Endi serverda o'lchash uchun benchmark skripti — kommentda unga havola qildim:

Endi haqiqiy servisni ishga tushirib, oldin/keyin farqini o'lchayman.

Kutayotganda end-to-end test skriptini tayyorlayman:

107ms — cold so'zlar ham. "Oldin" raqamini ham o'lchab, taqqoslash aniq bo'lsin:

Startup logi tasdiqladi: har bir ovoz ~2.1s, endi bir marta. Endi eski kodni ham o'lchayman — taqqoslash halol bo'lishi uchun.

Kutayotganda konstruktor argumentlarini tekshiraman — bir shubham bor:

Eski kod ham tayyor. Taqqoslaymiz:

Aniq tasdiq — **ballar bit-ma-bit bir xil, tezlik 21x**. Endi eski serverni to'xtatib, o'z kodimni qaytaraman.

Endi aniqlagan uch nuqsonni tuzataman — birinchisi, `punctuation_marks` argumenti ortiqcha va versiyaga bog'liq:

Ikkinchisi — `Separator` yaratilishida poyga (race) bor, uni qulf ostiga olaman:

Uchinchisi — trimmingdan keyin ham `PAD_S` to'ldirish saqlanishi kerak, aks holda tiqiz yozuvda so'z boshidagi undosh yo'qoladi:

Endi tuzatilgan kodni qayta sinayman — trimming va int8 yo'llari ham ishlashini tekshirib.

Kutayotganda 

…(qisqartirildi)

<sub>session `9a587b0b` · branch `main` · 67 ta qadam</sub>

---

# 🦖 Dino Evolution

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen?style=flat-square)](requirements.txt)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Dino](https://img.shields.io/badge/🦖-DQN%20%2B%20neuroevolution-2ea44f?style=flat-square)](#как-это-учится)

Chrome Dino учится играть сам: **DQN + нейроэволюция** в браузерной вкладке на твоём
компьютере, на оригинальной физике `offline.js`. До 30 динозавров играют одновременно,
лучшие сети дают потомство со следующего поколения, а прогресс сохраняется каждые 30 секунд.

![Dino Evolution](docs/demo.png)

## Что это

Проект добавляет к классическому Chrome Dino отдельную AI-страницу `src/index_ai.html`.
Оригинальные `offline.js`, `styles.css`, `index.html` и спрайты **не изменены** — проверяется
по SHA-256 (`python dino_tools.py check`).

Нейросеть учится не «по видео», а сама: смотрит на 9 признаков сцены, выбирает одно из трёх
действий (бежать / прыгать / приседать) и получает награду за пройденные препятствия.

## Возможности

- 🧠 **DQN без зависимостей** — сеть 9 → 128 → 128 → 3 написана на чистом JavaScript.
- 🧬 **Нейроэволюция** — два лучших динозавра передают веса следующему поколению, потомки мутируют.
- 👥 **5–30 агентов** — количество меняется на лету, строй пересобирается вокруг лучшей сети.
- 🏆 **Hall of fame** — лучшая сеть не теряется, даже если поколение вышло слабым.
- 🎓 **Ассист-учитель** — в первых поколениях помогает правилом безопасности, плавно затухает до 35 %.
- 💾 **Автосохранение** — состояние и replay buffer пишутся в `checkpoints/` каждые 30 секунд.
- ⏯️ **Управление** — `S` сохранить, `Пробел` пауза, `Esc` сохранить и выйти.
- 🧪 **Проверки** — headless-тесты Playwright, оригинальность файлов, миграция чекпоинтов.

## Быстрый старт

Нужен только Python 3.10+ (сторонних пакетов нет).

```bash
git clone https://github.com/Folleenn/dino-evolution.git
cd dino-evolution
python main.py
```

Скрипт поднимает локальный сервер на `http://127.0.0.1:8765` и открывает AI-страницу.
На Windows то же самое делает `run_windows.bat`.

Всё работает **локально**: Python только раздаёт файлы и сохраняет чекпоинты, а сеть
считается в JavaScript в открытой вкладке. Облако, аккаунт и интернет не нужны.

> Если порт занят — поменяй `8765` в конце `main.py`.

## Управление

| Клавиша | Действие |
| --- | --- |
| `Пробел` | пауза / продолжить |
| `S` | сохранить чекпоинт прямо сейчас |
| `Esc` | сохранить и остановить сессию |

В правом верхнем углу — HUD: поколение, живые особи, ε, счёт, HI, средняя награда,
кактусы лидера и лишние прыжки. Там же выбирается количество динозавров.

## Как это учится

- **Вход:** 9 нормализованных признаков (расстояние до препятствия, его ширина/высота, скорость,
  позиция и состояние динозавра).
- **Сеть:** два скрытых слоя по 128 нейронов, три выхода — бежать, прыгать, приседать.
- **Награда:** +5 за пройденный кактус, штраф −0.5 за прыжок вне окна, бонусы за правильный присяд.
- **Обучение:** DQN (replay buffer, target network, ε-greedy) + эволюция: лучшие две особи
  становятся родителями, остальные — их мутировавшие копии.
- **Конец поколения:** счёт 15 000 на табло (≈10–13 минут), а не таймер. Потолок нужен,
  чтобы поколения сменялись и обучение не зависало на одном бесконечном забеге.
- **Физика:** только оригинальные `Trex.startJump`, `Trex.updateJump`, `Trex.setDuck` —
  отдельной гравитации и «читерских» телепортов нет.

Подробный разбор механики, наград и исправлений — в [README_RU.md](README_RU.md).

## Что будет с обучением на GitHub

Коротко: **заново обучать не придётся, но есть нюанс.**

| Файл | Что внутри | В репозитории |
| --- | --- | --- |
| `checkpoints/latest.json` | полное live-состояние: все сети, replay buffer, статистика (~14 МБ) | ❌ в `.gitignore` |
| `checkpoints/pretrained.json` | компактный снимок: только лучшая сеть (~385 КБ) | ✅ да |
| `t-rex-runner-develop/seed_weights.js` | стартовые веса из PyTorch | ✅ да |

Порядок загрузки в `evolution.js`:

1. `GET /api/load` — локальный `checkpoints/latest.json`. Если он есть, игра продолжается
   ровно с того же поколения, со всем replay buffer.
2. Если live-состояния нет — `GET /checkpoints/pretrained.json`. Свежий клон стартует
   **с поколения 53 и лучшей сетью**, а не с нуля. Replay buffer пустой и наполнится
   заново за пару минут — сеть уже умеет играть, это нормально.
3. Если нет и его — `seed_weights.js` и поколение 1.

`latest.json` намеренно не коммитится: он весит 14 МБ и перезаписывается каждые 30 секунд,
то есть каждый запуск создавал бы огромный дифф. В git лежит только компактный
`pretrained.json` — его можно спокойно перезаписывать локально, git его не тронет.

**Хочу начать совсем с нуля:** удали локальный `checkpoints/latest.json` (продолжит
с pretrained) и `checkpoints/pretrained.json` (тогда старт с `seed_weights.js`, поколение 1).

Текущий снимок: поколение **53**, лучший забег — **15 000 очков** (потолок поколения)
и **1 025 кактусов** за жизнь, ε = 0.

## Структура проекта

```text
dino-evolution/
├─ main.py                     # локальный сервер + /api/load + /api/save
├─ dino_tools.py               # оригинальность, миграция, статистика, проверка весов
├─ smoke_test.py               # headless-проверка страницы (Playwright)
├─ pause_test.py               # проверка паузы
├─ train_probe.py              # кривая обучения и разбор смертей
├─ run_windows.bat
├─ requirements.txt
├─ seed_weights.json           # исходные веса PyTorch в JSON
├─ docs/demo.png
├─ checkpoints/
│  ├─ pretrained.json          # в git: лучшая сеть
│  └─ latest.json              # локально: полное состояние (gitignore)
└─ t-rex-runner-develop/
   ├─ seed_weights.js          # веса для браузера
   └─ src/
      ├─ index.html            # оригинал
      ├─ offline.js            # оригинал, физика и игровой цикл
      ├─ styles.css            # оригинал
      ├─ index_ai.html         # AI-страница (широкое поле)
      └─ evolution.js          # DQN, эволюция, награды, HUD
```

## Проверки

```bash
python dino_tools.py check   # хеши оригинала + форма весов + последние поколения
python dino_tools.py stats   # краткая статистика обучения
```

Headless-тесты требуют Playwright (в проект он не входит):

```bash
python smoke_test.py
python pause_test.py
```

Ожидаемый вывод: `original game files: 9/9 unchanged`, `SMOKE OK`.

## Лицензия и благодарности

Код AI-слоя (`evolution.js`, `index_ai.html`, Python-утилиты) — **MIT**, см. [LICENSE](LICENSE).

Игровое ядро — [t-rex-runner](https://github.com/litetex/t-rex-runner) (обновлённая версия
[wayou/t-rex-runner](https://github.com/wayou/t-rex-runner)), исходно из Chromium
(`components/neterror/resources/offline.js`). Права на игру и спрайты принадлежат их авторам;
этот репозиторий добавляет только слой обучения и не претендует на оригинальные ассеты.

---

**In short:** Chrome Dino learns with DQN + neuroevolution in the browser. No dependencies,
original physics untouched, 5–30 agents, autosave every 30 s. A fresh clone resumes from
generation 53 (`checkpoints/pretrained.json`); the 14 MB live state stays out of git.

#!/bin/bash
set -e

# ── цвета ──────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { echo -e "${GREEN}✅ $1${NC}"; }
warn() { echo -e "${YELLOW}⚠️  $1${NC}"; }
err()  { echo -e "${RED}❌ $1${NC}"; exit 1; }

echo ""
echo "🎓 ExamPrep RAG — ассистент подготовки к экзамену"
echo "──────────────────────────────────────────────────"

# ── 1. python ──────────────────────────────────────────────────────────────
if command -v python3 &>/dev/null; then
    ok "Python: $(python3 --version)"
else
    err "Python3 не найден. Установи с https://python.org"
fi

# ── 2. venv ────────────────────────────────────────────────────────────────
if [ ! -d "venv" ]; then
    warn "Создаю виртуальное окружение..."
    python3 -m venv venv
    ok "venv создан"
fi
source venv/bin/activate

# ── 3. зависимости ─────────────────────────────────────────────────────────
if ! python3 -c "import rank_bm25" &>/dev/null; then
    warn "Устанавливаю зависимости (первый раз ~2 мин)..."
    python3 -m pip install --upgrade pip -q
    python3 -m pip install -r requirements.txt -q
    ok "Зависимости установлены"
else
    ok "Зависимости уже установлены"
fi

# ── 4. .env ────────────────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
    warn ".env не найден. Создаю из шаблона..."
    cp .env.example .env
    echo ""
    echo "  Открой файл .env и впиши свой API ключ:"
    echo "  LLM_API_KEY=sk-xxxxxxxxxxxxxxxx"
    echo ""
    read -p "  Нажми Enter когда заполнишь .env..." _
fi

# проверяем что ключ не дефолтный
if grep -q "sk-your-token-here" .env; then
    err "В .env стоит placeholder-ключ. Замени LLM_API_KEY на реальный токен."
fi
ok ".env настроен"

# ── 5. запуск ──────────────────────────────────────────────────────────────
echo ""
python3 main.py "$@"

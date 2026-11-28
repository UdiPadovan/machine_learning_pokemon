import json
import re
import base64
from io import BytesIO
from pathlib import Path
import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from tensorflow import keras

# ============================================================
# CAMINHOS E CONFIGURAÇÕES DA PÁGINA
# ============================================================
st.markdown("""
<style>
    div[data-testid="stStatusWidget"],
    div[data-testid="stAppRunningIndicator"],
    [data-testid="stStatusWidget"],
    .stStatusWidget,
    div[class*="StatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }
</style>
""", unsafe_allow_html=True)

# Localiza os arquivos tanto quando este app.py está na raiz do projeto
# quanto quando está dentro de uma subpasta (por exemplo, src/).
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
# Mantém o caminho-base original usado pelo restante da interface/assets.
BASE_DIR = APP_DIR.parent.parent


def find_project_file(filename):
    candidates = [
        APP_DIR / "model" / filename,
        PROJECT_DIR / "model" / filename,
        BASE_DIR / "model" / filename,
        APP_DIR / filename,
        PROJECT_DIR / filename,
        BASE_DIR / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Mantém um caminho previsível para que a mensagem de erro seja clara.
    return APP_DIR / "model" / filename


MODEL_PATH = find_project_file("pokemon_model_v2.keras")
CLASS_NAMES_PATH = find_project_file("class_names.json")

ICON_URL = "https://img.icons8.com/?size=100&id=45658&format=png&color=000000"

st.set_page_config(
    page_title="PokéVision",
    page_icon=ICON_URL,
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Carregamento robusto dos fundos: procura nas pastas usuais do projeto,
# inclusive quando o app.py é executado a partir de outra pasta ou no Windows.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@st.cache_data(show_spinner=False)
def _image_search_roots():
    roots = []
    for base in (APP_DIR, PROJECT_DIR, BASE_DIR, Path.cwd()):
        for candidate in (
            base,
            base / "assets",
            base / "assets" / "image",
            base / "assets" / "images",
            base / "image",
            base / "images",
            base / "img",
            base / "static",
            base / "static" / "images",
        ):
            try:
                resolved = candidate.resolve()
                if resolved not in roots and resolved.exists() and resolved.is_dir():
                    roots.append(resolved)
            except (OSError, RuntimeError):
                continue
    return roots


@st.cache_data(show_spinner=False)
def _find_background_file(filename):
    """Busca o arquivo ignorando maiúsculas/minúsculas e a extensão."""
    requested = Path(filename)
    stem = requested.stem.casefold()
    candidates = []
    for root in _image_search_roots():
        # Primeiro tenta o caminho exato, que é mais rápido.
        exact = root / filename
        if exact.is_file():
            return exact
        # Depois verifica variações de maiúsculas e extensões.
        try:
            for item in root.iterdir():
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                    if item.stem.casefold() == stem:
                        candidates.append(item)
        except (OSError, PermissionError):
            pass
    return candidates[0] if candidates else None


@st.cache_data(show_spinner=False)
def _image_data_uri(path):
    """Converte fundos em WebP otimizado e guarda o resultado em cache.

    Reduz o tamanho do CSS/HTML que transporta o fundo em Base64 sem alterar
    os arquivos originais do projeto.
    """
    if not path:
        return ""

    path = Path(path)
    if not path.is_file():
        return ""

    try:
        with Image.open(path) as source:
            image = source.copy()
            image.thumbnail((1920, 1080), Image.Resampling.LANCZOS)

            # WebP costuma ser muito menor que PNG/JPEG para fundos fotográficos.
            output = BytesIO()
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGBA" if "transparency" in image.info else "RGB")
            image.save(output, format="WEBP", quality=84, method=4)
            encoded = base64.b64encode(output.getvalue()).decode("ascii")
            return f"data:image/webp;base64,{encoded}"
    except (OSError, ValueError):
        return ""


@st.cache_data(show_spinner=False)
def load_bg_base64():
    for name in (
        "fundo_floresta.jpg", "fundo_floresta.png", "fundo_floresta.jpeg",
        "fundo_floresta.webp", "floresta_fundo.jpg", "fundo_grama.jpg",
    ):
        path = _find_background_file(name)
        if path:
            data_uri = _image_data_uri(path)
            if data_uri:
                return data_uri
    return ""


bg_css_url = load_bg_base64()

# Fundos por tipo. São mantidos os nomes existentes; a busca também aceita
# extensões diferentes e nomes com letras maiúsculas/minúsculas.
TYPE_BACKGROUNDS = {
    "ground": "fundo_caverna.jpg", "rock": "fundo_caverna.jpg",
    "poison": "fundo_cemiterio.jpg", "psychic": "fundo_cemiterio.jpg",
    "ghost": "fundo_cemiterio.jpg",
    "flying": "fundo_ceu.jpg", "electric": "fundo_ceu.jpg",
    "fire": "fundo_deserto.jpg", "dragon": "fundo_deserto.jpg",
    "grass": "fundo_floresta.jpg", "bug": "fundo_floresta.jpg",
    "fighting": "fundo_luta.jpg", "normal": "fundo_luta.jpg",
    "water": "fundo_praia.jpg", "ice": "fundo_praia.jpg",
}


@st.cache_data(show_spinner=False)
def load_pokemon_background(types):
    selected_background = "fundo_floresta.jpg"
    for pokemon_type in (types or []):
        if str(pokemon_type).lower() in TYPE_BACKGROUNDS:
            selected_background = TYPE_BACKGROUNDS[str(pokemon_type).lower()]
            break

    path = _find_background_file(selected_background)
    if path:
        data_uri = _image_data_uri(path)
        if data_uri:
            return data_uri
    # Se o fundo específico não existir, usa o fundo principal; se nenhum
    # arquivo estiver disponível, o CSS da página continua com uma cor de base.
    return bg_css_url

# Cores por Tipo
TYPE_COLORS = {
    "grass": "#48d0b0", "fire": "#fb6c6c", "water": "#76bdfe",
    "electric": "#ffd86f", "poison": "#a040a0", "bug": "#a8b820",
    "normal": "#a8a878", "flying": "#a890f0", "ground": "#e0c068",
    "rock": "#b8a038", "ice": "#98d8d8", "fighting": "#c03028",
    "psychic": "#f85888", "ghost": "#705898", "dragon": "#7038f8",
    "dark": "#705848", "steel": "#b8b8d0", "fairy": "#f0b6bc"
}

TRANSLATE_TYPES = {
    "normal": "Normal", "fire": "Fogo", "water": "Água",
    "electric": "Elétrico", "grass": "Planta", "ice": "Gelo",
    "fighting": "Luta", "poison": "Veneno", "ground": "Terra",
    "flying": "Voador", "psychic": "Psíquico", "bug": "Inseto",
    "rock": "Pedra", "ghost": "Fantasma", "dragon": "Dragão",
    "dark": "Sombrio", "steel": "Aço", "fairy": "Fada"
}

# ============================================================
# CONFIGURAÇÃO DAS INSÍGNIAS
# ============================================================

APP_DIR = Path(__file__).resolve().parent

BADGES = [
    {"name": "Rocha", "file": "Insignia_Rocha.webp"},
    {"name": "Cascata", "file": "Insignia_Cascata.webp"},
    {"name": "Trovão", "file": "Insignia_Trovao.webp"},
    {"name": "Arco-íris", "file": "Insignia_Arcoiris.webp"},
    {"name": "Alma", "file": "Insignia_Alma.webp"},
    {"name": "Pântano", "file": "Insignia_Pantano.webp"},
    {"name": "Vulcão", "file": "Insignia_Vulcao.webp"},
    {"name": "Terra", "file": "Insignia_Terra.webp"}
]


def calculate_badge_count(total):

    if total >= 10:
        return 1
    elif total == 9:
        return 2
    elif total == 8:
        return 3
    elif total == 7:
        return 4
    elif total == 6:
        return 5
    elif total in [4, 5]:
        return 6
    elif total in [2, 3]:
        return 7
    else:
        return 8



@st.cache_data(show_spinner=False)
def _find_badge_path(filename):
    """Localiza cada insígnia uma vez, inclusive em subpastas do projeto."""
    app_dir = Path(__file__).resolve().parent
    project_dir = app_dir.parent
    possible_paths = [
        app_dir / filename,
        project_dir / filename,
        project_dir / "assets" / filename,
        project_dir / "assets" / "image" / filename,
        project_dir / "data" / filename,
        project_dir / "data" / "insignias" / filename,
        project_dir / "src" / "assets" / filename,
    ]

    image_path = next((path for path in possible_paths if path.is_file()), None)
    if image_path is None:
        try:
            image_path = next(project_dir.rglob(filename), None)
        except (OSError, PermissionError):
            image_path = None
    return image_path


@st.cache_data(show_spinner=False)
def load_badge_image(filename, earned=True):
    image_path = _find_badge_path(filename)
    if image_path is None:
        return None

    try:
        with Image.open(image_path) as source:
            img = source.convert("RGBA")
        if not earned:
            img = img.convert("L").convert("RGBA")
        return img
    except (OSError, ValueError):
        return None



TRANSLATE_STATS = {
    "HP": "HP",
    "ATTACK": "Ataque",
    "DEFENSE": "Defesa",
    "SP. ATTACK": "Atq. Esp.",
    "SP. DEFENSE": "Def. Esp.",
    "SPEED": "Velocidade"
}

MAX_STATS = {
    "HP": 255, "ATTACK": 190, "DEFENSE": 230,
    "SP. ATTACK": 194, "SP. DEFENSE": 230, "SPEED": 180
}

TRANSLATE_LOCATIONS = {
    "Forest Of Focus": "Floresta do Foco",
    "Training Lowlands": "Planícies de Treino",
    "Max Den": "Ninho Max",
    "Area": "Área",
    "Route": "Rota",
    "Cave": "Caverna",
    "Mountain": "Montanha",
    "Lake": "Lago",
    "City": "Cidade",
    "Town": "Vila",
    "Sea": "Mar"
}

def translate_location_text(location_str):
    for en, pt in TRANSLATE_LOCATIONS.items():
        location_str = location_str.replace(en, pt)
    return location_str

def translate_pokedex_text(text):
    if not text:
        return "Um Pokémon fascinante registrado na Pokédex oficial."
    
    # Limpa caracteres estranhos de quebra de linha da Pokédex
    clean_text = text.replace("\n", " ").replace("\f", " ").strip()

    # Tradução via API MyMemory (gratuita)
    try:
        api_url = f"https://api.mymemory.translated.net/get?q={requests.utils.quote(clean_text)}&langpair=en|pt-BR"
        resp = requests.get(api_url, timeout=3)
        if resp.status_code == 200:
            translated = resp.json()["responseData"]["translatedText"]
            if translated and not translated.startswith("MYMEMORY WARNING"):
                return translated
    except Exception:
        pass

    # Tradução direta caso a API falhe
    common_phrases = {
        "When it swings its burning tail, it elevates the temperature to unbearably high levels.":
            "Quando balança a sua cauda em chamas, ele eleva a temperatura a níveis insuportavelmente altos.",
        "Spits fire that is hot enough to melt boulders. Known to cause forest fires unintentionally.":
            "Cospe fogo quente o suficiente para derreter rochas. Conhecido por causar incêndios florestais sem intenção."
    }
    
    return common_phrases.get(clean_text, clean_text)

# ============================================================
# ESTILIZAÇÃO CSS GLOBAL
# ============================================================

# Carrega as fontes sem @import (evita uma cadeia extra de requisições CSS).
# Bootstrap Icons é carregado apenas no card HTML que realmente usa esses ícones.
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Outfit:wght@600;800;900&display=swap" rel="stylesheet">
    """,
    unsafe_allow_html=True,
)

st.markdown(f"""
<style>
    
    h1, h2, h3 {{
        font-family: 'Press Start 2P', cursive !important;
    }}

/* Área principal de Upload */
    div[data-testid="stFileUploader"],
    section[data-testid="stFileUploadDropzone"] {{
        background-color: #f8f9fa !important;
          }}

    /* Remove fundos escuros de qualquer container interno do uploader */
    div[data-testid="stFileUploader"] div,
    section[data-testid="stFileUploadDropzone"] div,
    section[data-testid="stFileUploadDropzone"] section {{
        background-color: transparent !important;
    }}

    /* Força textos e ícones internos a ficarem visíveis e escuros */
    div[data-testid="stFileUploader"] *,
    section[data-testid="stFileUploadDropzone"] * {{
        color: #111111 !important;
    }}

    /* Botão interno de seleção de arquivo dentro do uploader */
    div[data-testid="stFileUploader"] button {{
        background-color: #ffffff !important;
        color: #111111 !important;
        border: 2px solid #000000 !important;
        border-radius: 6px !important;
    }}

    div[data-testid="stFileUploader"] button:hover {{
        background-color: #ff4b4b !important;
        color: #ffffff !important;
    }}

    /* 2. Correção dos Botões do Streamlit (como o "Abrir Montagem do Time") */
    .stButton button {{
        background-color: #ff4b4b !important;
        color: #ffffff !important;
        border: 3px solid #000000 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        box-shadow: 3px 3px 0px #000000 !important;
        transition: all 0.1s ease !important;
    }}

    .stButton button:hover {{
        background-color: #ff3333 !important;
        color: #ffffff !important;
        transform: translate(-2px, -2px) !important;
        box-shadow: 5px 5px 0px #000000 !important;
    }}

    .stButton button:active {{
        transform: translate(2px, 2px) !important;
        box-shadow: 1px 1px 0px #000000 !important;
    }}

    
    header[data-testid="stHeader"], footer, #MainMenu {{
        display: none !important;
        visibility: hidden !important;
    }}

    html, body, .stAppViewContainer, .stApp {{
        margin: 0 !important;
        padding: 0 !important;
        background-image: {f"url('{bg_css_url}')" if bg_css_url else 'linear-gradient(135deg, #203a2d, #101820)'} !important;
        background-size: cover !important;
        background-position: center center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
        font-family: 'Outfit', sans-serif !important;
        overflow-x: hidden !important;
    }}
    
    .stMainBlockContainer, .block-container {{
        padding: 20px 0rem !important;
        max-width: 620px !important;
        margin: 0 auto !important;
    }}

    div[data-element-id="stElementContainer"]:has(button[key="hidden_close_btn"]),
    div:has(> button[key="hidden_close_btn"]) {{
        display: none !important;
        height: 0px !important;
        margin: 0px !important;
        padding: 0px !important;
    }}

    iframe {{
        border: none !important;
        width: 100vw !important;
        height: 100vh !important;
        display: block !important;
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
    }}

    .retro-pokedex-frame {{
        background-color: #ff3b30;
        border: 4px solid #000000;
        border-radius: 24px;
        padding: 20px;
        box-shadow: 0 15px 35px rgba(0,0,0,0.6);
        position: relative;
    }}

    .retro-top-bar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 12px;
        border-bottom: 4px solid #000000;
        margin-bottom: 16px;
    }}

    .retro-big-lens {{
        width: 55px;
        height: 55px;
        background: radial-gradient(circle at 35% 35%, #00e5ff 0%, #0088cc 60%, #003366 100%);
        border-radius: 50%;
        border: 4px solid #000000;
        box-shadow: inset 0 0 10px rgba(255,255,255,0.8);
    }}

    .retro-title-area {{
        display: flex;
        align-items: center;
        gap: 10px;
    }}

    .retro-pokedex-title {{
        font-family: 'Press Start 2P', cursive;
        font-size: 1.1rem;
        color: #000000;
        margin: 0;
        text-transform: uppercase;
    }}

    .retro-pokeball-icon {{
        width: 30px;
        height: 30px;
        background: linear-gradient(#ff3b30 50%, #ffffff 50%);
        border: 3px solid #000000;
        border-radius: 50%;
        display: inline-block;
        position: relative;
    }}
    .retro-pokeball-icon::after {{
        content: '';
        position: absolute;
        top: 50%; left: 50%;
        transform: translate(-50%, -50%);
        width: 8px; height: 8px;
        background: #ffffff;
        border: 2px solid #000000;
        border-radius: 50%;
    }}

    /* Container branco das abas */
    div[data-testid="stTabs"] {{
        background: #ffffff !important;
        border: 4px solid #000000 !important;
        border-radius: 14px !important;
        padding: 12px !important;
        box-shadow: inset 0 0 8px rgba(0,0,0,0.15) !important;
    }}

    div[data-testid="stTabs"] p,
    div[data-testid="stTabs"] label,
    div[data-testid="stTabs"] span,
    div[data-testid="stTabs"] h1,
    div[data-testid="stTabs"] h2,
    div[data-testid="stTabs"] h3 {{
        color: #111111 !important;
    }}

    div[data-testid="stTabList"],
    div[data-testid="stTabHeaderList"] {{
        border-bottom: 3px solid #000000 !important;
        padding-bottom: 8px !important;
        gap: 8px !important;
        background-color: transparent !important;
    }}

    /* Botão da aba INATIVA */
    button[data-baseweb="tab"] {{
        background-color: #e0e0e0 !important;
        color: #111111 !important;
        border-radius: 8px !important;
        font-family: 'Press Start 2P', cursive !important;
        font-size: 0.65rem !important;
        padding: 10px 14px !important;
        border: 2px solid #000000 !important;
        opacity: 1 !important;
        transition: background-color 0.2s ease !important;
    }}

    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] span,
    button[data-baseweb="tab"] div {{
        color: #111111 !important;
        font-family: 'Press Start 2P', cursive !important;
        font-weight: bold !important;
        opacity: 1 !important;
    }}

    /* HOVER VERMELHO nas abas */
    button[data-baseweb="tab"]:hover {{
        background-color: #ff4b4b !important;
        color: #ffffff !important;
    }}

    button[data-baseweb="tab"]:hover p,
    button[data-baseweb="tab"]:hover span,
    button[data-baseweb="tab"]:hover div {{
        color: #ffffff !important;
    }}

    /* Aba SELECIONADA (Verde GameBoy) */
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: #8bac0f !important;
        color: #000000 !important;
        box-shadow: 2px 2px 0px #000000 !important;
    }}

    div[data-baseweb="tab-highlight"] {{
        background-color: transparent !important;
        display: none !important;
    }}

    
    div[data-testid="stFileUploadDropzone"] {{
        background-color: #ffffff !important;
        border: 2px dashed #000000 !important;
        border-radius: 8px !important;
    }}

    div[data-testid="stCameraInput"] button {{
        background-color: #ff3b30 !important;
        color: white !important;
        font-family: 'Press Start 2P', cursive !important;
        font-size: 0.7rem !important;
        border: 3px solid #000000 !important;
        border-radius: 8px !important;
        padding: 8px 16px !important;
        box-shadow: 0 4px 0px #000000 !important;
    }}

    .retro-bottom-panel {{
        margin-top: 16px;
        background-color: #4a4a4a;
        border: 4px solid #000000;
        border-radius: 12px;
        padding: 14px;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }}

    .retro-name-type-bar {{
        background-color: #8bac0f;
        border: 3px solid #000000;
        border-radius: 6px;
        padding: 6px 12px;
        font-family: 'Press Start 2P', cursive;
        font-size: 0.68rem;
        color: #0f380f;
        display: flex;
        justify-content: space-between;
    }}

    .retro-controls-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}

    .retro-dpad {{
        width: 50px;
        height: 50px;
        position: relative;
        flex-shrink: 0;
    }}
    .retro-dpad-cross {{
        background: #222222;
        border: 2px solid #000000;
        position: absolute;
    }}
    .retro-dpad-v {{ width: 16px; height: 50px; left: 17px; top: 0; border-radius: 3px; }}
    .retro-dpad-h {{ width: 50px; height: 16px; left: 0; top: 17px; border-radius: 3px; }}

    .retro-screen-desc {{
        background-color: #9bbc0f;
        border: 3px solid #000000;
        border-radius: 6px;
        padding: 8px;
        font-family: 'Press Start 2P', cursive;
        font-size: 0.58rem;
        color: #0f380f;
        text-align: center;
        flex: 1;
        margin: 0 10px;
        line-height: 1.3;
    }}

    .retro-action-btns {{
        display: flex;
        flex-direction: column;
        gap: 6px;
        flex-shrink: 0;
    }}

    .retro-btn-circle {{
        width: 24px;
        height: 24px;
        border-radius: 50%;
        border: 2px solid #000000;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Press Start 2P', cursive;
        font-size: 0.55rem;
        font-weight: bold;
    }}
    .btn-red {{ background-color: #ff3b30; color: #ffffff; }}
    .btn-green {{ background-color: #4cd964; color: #000000; }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# CARREGAMENTO DO MODELO & POKÉAPI
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Não encontrei o modelo em: {MODEL_PATH}. Coloque "
            "pokemon_model_v2.keras na pasta model do projeto."
        )
    # O modelo salvo já contém o pré-processamento dos pixels e a camada softmax.
    return keras.models.load_model(str(MODEL_PATH), compile=False)


@st.cache_data
def load_class_names():
    if not CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(
            f"Não encontrei {CLASS_NAMES_PATH}. O arquivo class_names.json "
            "precisa conter os 151 nomes na MESMA ordem usada no treinamento. "
            "Não é seguro adivinhar essa ordem, pois isso pode exibir o Pokémon errado."
        )
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        names = json.load(f)

    if isinstance(names, dict):
        # Aceita mapeamentos como {"0": "bulbasaur", ...}, mantendo a ordem dos índices.
        try:
            names = [names[str(i)] for i in range(len(names))]
        except (KeyError, TypeError):
            raise ValueError("class_names.json precisa ser uma lista ou um dicionário indexado de 0 a 150.")

    if not isinstance(names, list) or len(names) != 151 or not all(isinstance(n, str) for n in names):
        raise ValueError("class_names.json precisa conter exatamente 151 nomes de classe em formato de lista.")
    return names


def clean_pokemon_name(raw_name):
    clean_name = re.sub(r'^[0-9]+[-_]*', '', str(raw_name))
    return clean_name.lower().strip().replace(" ", "-")


@st.cache_data(show_spinner=False)
def fetch_pokeapi_data(raw_pokemon_name):
    pokemon_name = clean_pokemon_name(raw_pokemon_name)
    url = f"https://pokeapi.co/api/v2/pokemon/{pokemon_name}"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            stats_map = {s["stat"]["name"]: s["base_stat"] for s in data["stats"]}
            
            weaknesses = set()
            for t in data["types"]:
                type_url = t["type"]["url"]
                type_resp = requests.get(type_url, timeout=3)
                if type_resp.status_code == 200:
                    damage_rel = type_resp.json()["damage_relations"]
                    for double_damage in damage_rel["double_damage_from"]:
                        w_name = double_damage["name"].lower()
                        translated_w = TRANSLATE_TYPES.get(w_name, w_name.capitalize())
                        weaknesses.add(translated_w)

            encounters_url = data["location_area_encounters"]
            encounters_resp = requests.get(encounters_url, timeout=3)
            locations = []
            if encounters_resp.status_code == 200:
                encounters_data = encounters_resp.json()
                for enc in encounters_data[:3]:
                    loc_name = enc["location_area"]["name"].replace("-", " ").title()
                    loc_name = translate_location_text(loc_name)
                    locations.append(loc_name)
            
            location_text = ", ".join(locations) if locations else "Inicial / Evolução"

            species_url = data["species"]["url"]
            species_resp = requests.get(species_url, timeout=3)
            pokedex_entry = "Um Pokémon fascinante registrado na Pokédex oficial."
            
            if species_resp.status_code == 200:
                species_data = species_resp.json()
                flavor_entries = species_data.get("flavor_text_entries", [])
                pt_entry = next((e["flavor_text"] for e in flavor_entries if e["language"]["name"] in ["pt", "pt-BR"]), None)
                en_entry = next((e["flavor_text"] for e in flavor_entries if e["language"]["name"] == "en"), None)
                
                if pt_entry:
                    pokedex_entry = pt_entry.replace("\n", " ").replace("\f", " ")
                elif en_entry:
                    pokedex_entry = translate_pokedex_text(en_entry)

            return {
                "id": data["id"],
                "name": data["name"].capitalize(),
                "height": data["height"] / 10.0,
                "weight": data["weight"] / 10.0,
                "types": [t["type"]["name"] for t in data["types"]],
                "weaknesses": list(weaknesses),
                "location": location_text,
                "pokedex_entry": pokedex_entry,
                "image_url": data["sprites"]["other"]["official-artwork"]["front_default"],
                "stats": {
                    "HP": stats_map.get("hp", 0),
                    "ATTACK": stats_map.get("attack", 0),
                    "DEFENSE": stats_map.get("defense", 0),
                    "SP. ATTACK": stats_map.get("special-attack", 0),
                    "SP. DEFENSE": stats_map.get("special-defense", 0),
                    "SPEED": stats_map.get("speed", 0)
                }
            }
    except Exception:
        pass

    return {
        "id": 5,
        "name": pokemon_name.capitalize(),
        "height": 1.1,
        "weight": 19.0,
        "types": ["fire"],
        "weaknesses": ["Água", "Terra", "Pedra"],
        "location": "Inicial / Evolução",
        "pokedex_entry": "Quando balança a sua cauda em chamas, ele eleva a temperatura a níveis insuportavelmente altos.",
        "image_url": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/5.png",
        "stats": {"HP": 58, "ATTACK": 64, "DEFENSE": 58, "SP. ATTACK": 80, "SP. DEFENSE": 65, "SPEED": 80}
    }

@st.cache_data(show_spinner=False)
def get_gen1_pokemon_names():
    url = "https://pokeapi.co/api/v2/pokemon?limit=151"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        return [
            pokemon["name"]
            for pokemon in data["results"]
        ]

    except requests.RequestException:
        return []

try:
    model = load_model()
    class_names = load_class_names()
except Exception as e:
    st.error(f"Erro ao carregar o modelo: {e}")
    st.stop()


# ============================================================
# PREDIÇÃO DA IA
# ============================================================
 
def prepare_image(image):
    """Prepara a imagem de entrada de acordo com o pré-processamento do treino.

    O treinamento com image_dataset_from_directory redimensiona a imagem inteira
    para 224x224 usando interpolação bilinear. Por isso, não fazemos crop central
    nem normalizamos os pixels aqui: o modelo MobileNetV2 já deve conter o
    preprocess_input no próprio grafo e receber pixels RGB na faixa 0..255.
    """
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    image = Image.alpha_composite(background, image).convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)

    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def _recognition_label(raw_name):
    """Converte o nome da pasta de treino em um nome consumível pela PokéAPI."""
    name = re.sub(r"^[0-9]+[-_]*", "", str(raw_name)).strip().lower()
    name = name.replace(".", "").replace(" ", "-").replace("_", "-")

    # Nomes especiais usados pela PokéAPI.
    aliases = {
        "mr-mime": "mr-mime",
        "farfetchd": "farfetchd",
        "mime-jr": "mime-jr",
    }
    return aliases.get(name, name)


def predict(image):
    """Combina previsões da imagem original, espelhada e com luz levemente ajustada.

    Todas as versões mantêm o enquadramento e a proporção da imagem: não há crop,
    detecção de objeto nem centralização. A imagem original e a espelhada têm maior
    peso; as variações suaves de brilho ajudam a reduzir a dependência da iluminação.
    Isso é inferência em tempo de uso (TTA), sem treinar novamente o modelo.
    """
    image_array = prepare_image(image)
    flipped_array = np.flip(image_array, axis=2).copy()

    # Variações pequenas de brilho, sem alterar o enquadramento nem as telas do app.
    original_darker = np.clip(image_array * 0.92, 0.0, 255.0).astype(np.float32)
    original_brighter = np.clip(image_array * 1.08, 0.0, 255.0).astype(np.float32)
    flipped_darker = np.flip(original_darker, axis=2).copy()
    flipped_brighter = np.flip(original_brighter, axis=2).copy()

    # Um único lote é mais eficiente que seis chamadas separadas ao modelo.
    views = np.concatenate([
        image_array,
        flipped_array,
        original_darker,
        original_brighter,
        flipped_darker,
        flipped_brighter,
    ], axis=0)
    predictions = np.asarray(model.predict(views, verbose=0))

    if predictions.ndim != 2 or predictions.shape[0] != 6:
        raise ValueError(
            "Formato inesperado de saída do modelo ao analisar as versões da imagem."
        )

    # A original e a espelhada somam 80% do peso; brilho ajustado soma 20%.
    # Assim, as versões alteradas ajudam, mas não dominam a previsão principal.
    raw_predictions = (
        predictions[0] * 0.40
        + predictions[1] * 0.40
        + predictions[2] * 0.05
        + predictions[3] * 0.05
        + predictions[4] * 0.05
        + predictions[5] * 0.05
    )

    if raw_predictions.ndim != 1:
        raw_predictions = raw_predictions.reshape(-1)

    if len(class_names) != len(raw_predictions):
        raise ValueError(
            f"O modelo retorna {len(raw_predictions)} classes, mas class_names.json "
            f"contém {len(class_names)} nomes. A ordem e a quantidade de classes "
            "precisam ser as mesmas usadas no treinamento."
        )

    if not np.all(np.isfinite(raw_predictions)):
        raise ValueError("A IA retornou valores inválidos ao analisar a imagem.")

    # A saída do modelo v2 é softmax. Só aplica softmax de contingência se a
    # saída não for uma distribuição de probabilidades válida.
    total = float(np.sum(raw_predictions))
    looks_like_probabilities = (
        np.all(raw_predictions >= 0.0)
        and np.all(raw_predictions <= 1.0)
        and np.isclose(total, 1.0, atol=1e-3)
    )
    if not looks_like_probabilities:
        shifted = raw_predictions - np.max(raw_predictions)
        exp_values = np.exp(shifted)
        denominator = float(np.sum(exp_values))
        if not np.isfinite(denominator) or denominator == 0:
            raise ValueError("Não foi possível converter a saída da IA em probabilidades.")
        raw_predictions = exp_values / denominator

    top_indices = np.argsort(raw_predictions)[-5:][::-1]
    results = []
    for index in top_indices:
        results.append({
            "name": _recognition_label(class_names[int(index)]),
            "confidence": float(raw_predictions[int(index)])
        })

    return results


# ============================================================
# ESTADOS E NAVEGAÇÃO
# ============================================================

if "current_view" not in st.session_state:
    st.session_state.current_view = "input"

if "team" not in st.session_state:
    st.session_state.team = []

if "team_selection" not in st.session_state:
    st.session_state.team_selection = ""

if "team_message" not in st.session_state:
    st.session_state.team_message = ""

# ============================================================
# CALLBACKS
# ============================================================

def open_team():
    st.session_state.current_view = "team"


def back_to_input():
    st.session_state.current_view = "input"


def add_selected_pokemon():
    selected = st.session_state.get("team_selection", "")

    if not selected:
        st.session_state.team_message = "Escolha um Pokémon primeiro."

    elif selected in st.session_state.team:
        st.session_state.team_message = "Esse Pokémon já está no seu time."

    elif len(st.session_state.team) >= 6:
        st.session_state.team_message = "Seu time já possui seis Pokémon."

    else:
        st.session_state.team.append(selected)
        st.session_state.team_message = f"{selected.capitalize()} adicionado ao time!"

    # Alteração permitida porque acontece no callback
    st.session_state.team_selection = ""


def remove_team_pokemon(index):
    if 0 <= index < len(st.session_state.team):
        removed = st.session_state.team.pop(index)
        st.session_state.team_message = f"{removed.capitalize()} foi removido."


def clear_team():
    st.session_state.team = []
    st.session_state.team_selection = ""
    st.session_state.team_message = "Equipe limpa com sucesso!"

# ============================================================
# TELA 2: CARD
# ============================================================

bg_css_url = load_bg_base64()

card_bg_css_url = bg_css_url
card_theme_color = "#fb6c6c"

if st.session_state.current_view == "card":
    
   
    if st.button("close_trigger", key="hidden_close_btn"):
        st.session_state.current_view = "input"
        st.rerun()

    pil_image = Image.open(st.session_state.image_source).convert("RGB")

    with st.spinner("Analisando Pokémon..."):
        results = predict(pil_image)
        best = results[0]
        poke_data = fetch_pokeapi_data(best["name"])
        card_bg_css_url = load_pokemon_background(poke_data["types"])

    primary_type = poke_data["types"][0].lower() if poke_data["types"] else "grass"
    card_theme_color = TYPE_COLORS.get(primary_type, "#fb6c6c")

    type_badges_html = ""
    for t in poke_data["types"]:
        translated_type = TRANSLATE_TYPES.get(t.lower(), t.capitalize())
        type_badges_html += f'<span class="type-badge">{translated_type}</span>'

    stats_bars_html = ""
    total_stats = sum(poke_data["stats"].values())
    
    for stat_key, stat_val in poke_data["stats"].items():
        translated_stat = TRANSLATE_STATS.get(stat_key, stat_key)
        max_val = MAX_STATS.get(stat_key, 200)
        percentage = min(int((stat_val / max_val) * 100), 100)
        bar_color = "#48d0b0" if percentage >= 50 else "#fb6c6c"
        
        stats_bars_html += f"""
        <div class="stat-row">
            <span class="stat-label">{translated_stat}</span>
            <span class="stat-value">{stat_val}</span>
            <div class="stat-bar-bg">
                <div class="stat-bar-fill" style="width: {percentage}%; background-color: {bar_color};"></div>
            </div>
        </div>
        """

    top5_html = ""
    for i, result in enumerate(results, start=1):
        clean_name = clean_pokemon_name(result["name"]).capitalize()
        percentage = result["confidence"] * 100
        top5_html += f"""
        <div class="prob-row">
            <span>{i}. {clean_name}</span>
            <span style="font-weight: 700;">{percentage:.1f}%</span>
        </div>
        """
        component_code = f"""
            <!DOCTYPE html>
            <html>
            <head>
            <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css">
            <style>
                * {{
                    box-sizing: border-box;
                    margin: 0;
                    padding: 0;
                    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
                }}
                html, body {{
            width: 100vw;
            height: 100vh;
            overflow: hidden;
            background-image: url('{card_bg_css_url}');
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
                
                .pokedex-app-container {{
                    width: 95%;
                    max-width: 780px;
                    height: 88vh;
                    max-height: 820px;
                    background-color: {card_theme_color};
                    border-radius: 32px;
                    position: relative;
                    display: flex;
                    flex-direction: column;
                    overflow: hidden;
                    box-shadow: 0 25px 50px rgba(0, 0, 0, 0.7);
                }}
        
                .pokeball-watermark {{
                    position: absolute;
                    right: -60px;
                    top: 40px;
                    width: 280px;
                    height: 280px;
                    opacity: 0.15;
                    background: radial-gradient(circle, transparent 40%, #ffffff 40%, #ffffff 50%, transparent 50%),
                                linear-gradient(#ffffff 45%, transparent 45%, transparent 55%, #ffffff 55%);
                    border-radius: 50%;
                    pointer-events: none;
                }}
        
                .app-header {{
                    padding: 24px 32px 10px 32px;
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    color: white;
                    z-index: 10;
                }}
                
                .back-btn {{
                    background: rgba(255, 255, 255, 0.22);
                    border: none;
                    color: white;
                    font-size: 20px;
                    cursor: pointer;
                    width: 42px;
                    height: 42px;
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    backdrop-filter: blur(5px);
                    transition: background 0.2s;
                }}
        
                .back-btn:hover {{
                    background: rgba(255, 255, 255, 0.4);
                }}
        
                .poke-title-section {{
                    padding: 0 32px;
                    color: white;
                    z-index: 10;
                    display: flex;
                    justify-content: space-between;
                    align-items: flex-end;
                }}
        
                .poke-name {{
                    font-size: 2.6rem;
                    font-weight: 800;
                    letter-spacing: -0.5px;
                    margin-bottom: 6px;
                }}
        
                .poke-id {{
                    font-size: 1.3rem;
                    font-weight: 700;
                    opacity: 0.85;
                }}
        
                .type-badges-container {{
                    display: flex;
                    gap: 10px;
                    margin-top: 6px;
                }}
        
                .type-badge {{
                    background: rgba(255, 255, 255, 0.25);
                    backdrop-filter: blur(8px);
                    color: white;
                    padding: 6px 18px;
                    border-radius: 20px;
                    font-size: 0.9rem;
                    font-weight: 700;
                    text-transform: capitalize;
                }}
        
                .artwork-container {{
                    width: 100%;
                    height: 270px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    position: relative;
                    z-index: 20;
                    margin-top: 0px;
                }}
        
                .artwork-img {{
                    max-height: 290px;
                    max-width: 85%;
                    object-fit: contain;
                    filter: drop-shadow(0 16px 20px rgba(0,0,0,0.32));
                    transition: transform 0.3s ease;
                }}
        
                .sheet-container {{
                    flex: 1;
                    background: white;
                    border-top-left-radius: 36px;
                    border-top-right-radius: 36px;
                    padding: 40px 32px 24px 32px;
                    margin-top: -35px;
                    z-index: 15;
                    display: flex;
                    flex-direction: column;
                    overflow-y: auto;
                }}
        
                .sheet-tabs {{
                    display: flex;
                    justify-content: space-between;
                    border-bottom: 2px solid #f0f0f5;
                    padding-bottom: 12px;
                    margin-bottom: 22px;
                }}
        
                .tab-item {{
                    font-size: 1rem;
                    font-weight: 700;
                    color: #8e8e93;
                    cursor: pointer;
                    position: relative;
                    padding: 6px 0;
                    transition: color 0.2s ease;
                }}
        
                .tab-item.active {{
                    color: #1c1c1e;
                }}
        
                .tab-item.active::after {{
                    content: '';
                    position: absolute;
                    bottom: -14px;
                    left: 0;
                    width: 100%;
                    height: 3px;
                    background-color: #6c5ce7;
                    border-radius: 3px;
                }}
        
                .tab-page {{
                    display: none;
                    animation: fadeIn 0.3s ease-in-out;
                }}
        
                .tab-page.active {{
                    display: block;
                }}
        
                .about-row {{
                    display: flex;
                    margin-bottom: 14px;
                    font-size: 1rem;
                }}
        
                .about-label {{
                    width: 130px;
                    color: #8e8e93;
                    font-weight: 600;
                }}
        
                .about-value {{
                    color: #2c3e50;
                    font-weight: 700;
                    flex: 1;
                }}
        
                .stat-row {{
                    display: flex;
                    align-items: center;
                    margin-bottom: 12px;
                    font-size: 0.95rem;
                }}
        
                .stat-label {{
                    width: 110px;
                    color: #8e8e93;
                    font-weight: 700;
                }}
        
                .stat-value {{
                    width: 50px;
                    font-weight: 800;
                    color: #2c3e50;
                }}
        
                .stat-bar-bg {{
                    flex: 1;
                    height: 8px;
                    background-color: #f0f0f5;
                    border-radius: 10px;
                    overflow: hidden;
                }}
        
                .stat-bar-fill {{
                    height: 100%;
                    border-radius: 10px;
                    transition: width 0.6s ease;
                }}
        
                .pokedex-quote {{
                    background: #f8f9fa;
                    border-left: 5px solid {card_theme_color};
                    padding: 16px 20px;
                    border-radius: 10px;
                    font-style: italic;
                    color: #4a5568;
                    font-size: 1rem;
                    line-height: 1.6;
                    margin-bottom: 15px;
                }}
        
                .prob-row {{
                    display: flex;
                    justify-content: space-between;
                    padding: 10px 16px;
                    background: #f8f9fa;
                    border-radius: 10px;
                    margin-bottom: 8px;
                    font-size: 0.95rem;
                    color: #2d3748;
                }}
        
                @keyframes fadeIn {{
                    from {{ opacity: 0; transform: translateY(6px); }}
                    to {{ opacity: 1; transform: translateY(0); }}
                }}
                
                .team-tab-container {{
                  background: #f8f9fa;
                  border: 3px solid #000;
                  border-radius: 12px;
                  padding: 20px;
                  margin-top: 10px;
                  text-align: center;
                }}
        
        .team-tab-title {{
            font-family: 'Press Start 2P', cursive;
            font-size: 0.85rem;
            color: #000;
            margin-bottom: 15px;
        }}
        
        .team-tab-description {{
            font-family: 'Outfit', sans-serif;
            font-size: 1rem;
            color: #444;
            margin-bottom: 18px;
        }}
        
        .team-tab-icon {{
            font-size: 40px;
            margin-bottom: 12px;
        }}
             /* ABA MEU TIME */
        
        .team-tab-container {{
            background: #f8f9fa;
            border: 3px solid #000;
            border-radius: 12px;
            padding: 22px 15px;
            margin-top: 12px;
            text-align: center;
            box-shadow: inset 0 0 8px rgba(0,0,0,0.12);
        }}
        
        .team-tab-title {{
            font-family: 'Press Start 2P', cursive;
            font-size: 0.85rem;
            color: #000;
            line-height: 1.8;
            margin-bottom: 18px;
        }}
        
        .team-tab-description {{
            font-family: 'Outfit', sans-serif;
            font-size: 1rem;
            font-weight: 600;
            color: #444;
            line-height: 1.5;
            margin-bottom: 18px;
        }}
        
        div.stButton > button[key="open_team"] {{
            background: #ff3b30 !important;
            color: #fff !important;
            border: 3px solid #000 !important;
            border-radius: 8px !important;
            font-family: 'Press Start 2P', cursive !important;
            font-size: 0.65rem !important;
            padding: 14px 10px !important;
            box-shadow: 0 5px 0 #000 !important;
            transition: all 0.15s ease !important;
        }}
        
        div.stButton > button[key="open_team"]:hover {{
            background: #d92d25 !important;
            transform: translateY(2px);
            box-shadow: 0 3px 0 #000 !important;
            color: #fff !important;
        }}
        
        div.stButton > button[key="open_team"]:active {{
            transform: translateY(5px);
            box-shadow: none !important;
        }}
            
        /* ========================================
           TELA MEU TIME - ESTILO POKEDEX
        ======================================== */
        
        .st-key-team-content {{
            background: #ffffff !important;
            border: 4px solid #000000 !important;
            border-radius: 16px !important;
            padding: 20px !important;
            margin-top: 12px !important;
            box-shadow: 0 8px 15px rgba(0,0,0,0.35) !important;
        }}
        
        /* Títulos */
        
        .st-key-team-content h2,
        .st-key-team-content h3 {{
            font-family: 'Press Start 2P', cursive !important;
            color: #000000 !important;
            font-size: 0.85rem !important;
            line-height: 1.8 !important;
        }}
        
        /* Textos */
        
        .st-key-team-content p,
        .st-key-team-content label {{
            color: #333333 !important;
            font-family: 'Outfit', sans-serif !important;
        }}
        
        /* Caixa de seleção */
        
        .st-key-team-content div[data-baseweb="select"] > div {{
            background-color: #2d2a27 !important;
            color: #ffffff !important;
            border: 3px solid #000000 !important;
            border-radius: 8px !important;
            min-height: 48px !important;
        }}
        
        .st-key-team-content div[data-baseweb="select"] * {{
            color: #ffffff !important;
        }}
        
        /* Botões */
        
        .st-key-team-content div.stButton > button {{
            background-color: #ff3b30 !important;
            color: #ffffff !important;
            border: 3px solid #000000 !important;
            border-radius: 8px !important;
            font-family: 'Press Start 2P', cursive !important;
            font-size: 0.58rem !important;
            padding: 12px 10px !important;
            box-shadow: 0 4px 0 #000000 !important;
            transition: 0.15s ease !important;
        }}
        
        .st-key-team-content div.stButton > button:hover {{
            background-color: #d92d25 !important;
            color: #ffffff !important;
            transform: translateY(2px);
            box-shadow: 0 2px 0 #000000 !important;
        }}
        
        /* Cartões dos Pokémon */
        
        div[class*="st-key-team-card"] {{
            background: #f3f3f3 !important;
            border: 3px solid #000000 !important;
            border-radius: 12px !important;
            padding: 12px !important;
            box-shadow: 0 4px 0 rgba(0,0,0,0.2);
        }}
        
        /* Imagens */
        
        .st-key-team-content img {{
            object-fit: contain !important;
        }}
        
        /* Mensagens */
        
        .st-key-team-content div[data-testid="stAlert"] {{
            border: 2px solid #000000 !important;
            border-radius: 8px !important;
        }}
        
        /* Separadores */
        
        .st-key-team-content hr {{
            border-color: #000000 !important;
        }}
            /* PAINEL DA ANÁLISE DO TIME */
        
        .st-key-analysis-content {{
            background-color: #ffffff !important;
            border: 4px solid #000000 !important;
            border-radius: 16px !important;
            padding: 20px !important;
            margin-top: 12px !important;
            box-shadow: 0 8px 18px rgba(0,0,0,0.4) !important;
        }}
        
        /* TÍTULOS */
        
        .st-key-analysis-content h1,
        .st-key-analysis-content h2,
        .st-key-analysis-content h3 {{
            color: #171717 !important;
            font-family: 'Press Start 2P', monospace !important;
            line-height: 1.8 !important;
        }}
        
        /* TEXTOS */
        
        .st-key-analysis-content p,
        .st-key-analysis-content label {{   
            color: #333333 !important;
            font-family: 'Outfit', sans-serif !important;
        }}
        
        /* ALERTAS DE FRAQUEZAS */
        
        .st-key-analysis-content [data-testid="stAlert"] {{
            background-color: #fff0d6 !important;
            border: 2px solid #000000 !important;
            border-radius: 9px !important;
            color: #332719 !important;
        }}
        
        /* IMAGENS DAS INSÍGNIAS */
        
        .st-key-analysis-content img {{
            object-fit: contain !important;
        }}
        
        /* SEPARADORES */
        
        .st-key-analysis-content hr {{
            border-color: #000000 !important;
        }}

/* =========================================
   TELA ANÁLISE & INSÍGNIAS
========================================= */

/* PAINEL PRINCIPAL */

.st-key-analysis-content {{
    background: #ffffff !important;
    border: 3px solid #080808 !important;
    border-radius: 15px !important;
    padding: 20px !important;
    margin: 12px auto !important;

    box-shadow:
        0 7px 0 #080808,
        0 12px 22px rgba(0,0,0,0.35) !important;
}}

/* TÍTULOS */

.st-key-analysis-content h1,
.st-key-analysis-content h2,
.st-key-analysis-content h3 {{
    color: #080808 !important;
    font-family: 'Press Start 2P', monospace !important;
    line-height: 1.8 !important;
}}

/* TEXTOS */

.st-key-analysis-content p,
.st-key-analysis-content label {{
    color: #222222 !important;
    font-family: 'Outfit', sans-serif !important;
}}

/* SUBTÍTULOS */

.st-key-analysis-content h4 {{
    color: #292929 !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 800 !important;
}}

/* CLASSIFICAÇÃO E INSÍGNIAS */

.st-key-analysis-content [data-testid="stVerticalBlockBorderWrapper"] {{
    background: #f3f3f3 !important;
    border: 2px solid #080808 !important;
    border-radius: 12px !important;
}}

/* ALERTAS */

.st-key-analysis-content [data-testid="stAlert"] {{
    border: 2px solid #080808 !important;
    border-radius: 9px !important;
}}

/* IMAGENS */

.st-key-analysis-content img {{
    object-fit: contain !important;
}}

/* SEPARADORES */

.st-key-analysis-content hr {{
    border-color: #080808 !important;
    margin: 22px 0 !important;
}}

        
            </style>
            </head>
            <body>
        
            <div class="pokedex-app-container">
                <div class="pokeball-watermark"></div>
        
                <div class="app-header">
                    <button class="back-btn" onclick="closeCard()"><i class="bi bi-arrow-left"></i></button>
                    <span style="font-weight: 700; font-size: 1.1rem; opacity: 0.9;">PokéVision UI</span>
                    <span style="font-size: 20px;"><i class="bi bi-heart-fill"></i></span>
                </div>
        
                <div class="poke-title-section">
                    <div>
                        <div class="poke-name">{poke_data['name']}</div>
                        <div class="type-badges-container">
                            {type_badges_html}
                        </div>
                    </div>
                    <div class="poke-id">#{poke_data['id']:03d}</div>
                </div>
        
                <div class="artwork-container">
                    <img src="{poke_data['image_url']}" class="artwork-img" alt="{poke_data['name']}">
                </div>
        
                <div class="sheet-container">
                    <div class="sheet-tabs">
                        <span class="tab-item active" onclick="switchTab('about', this)">Sobre</span>
                        <span class="tab-item" onclick="switchTab('stats', this)">Estatísticas</span>
                        <span class="tab-item" onclick="switchTab('pokedex', this)">Pokédex</span>
                        <span class="tab-item" onclick="switchTab('ia', this)">Precisão IA</span>
                    </div>
        
                    <div id="tab-about" class="tab-page active">
                        <div class="about-row">
                            <span class="about-label">Altura</span>
                            <span class="about-value">{poke_data['height']} m</span>
                        </div>
                        <div class="about-row">
                            <span class="about-label">Peso</span>
                            <span class="about-value">{poke_data['weight']} kg</span>
                        </div>
                        <div class="about-row">
                            <span class="about-label">Localização</span>
                            <span class="about-value">{poke_data['location']}</span>
                        </div>
                        <div class="about-row">
                            <span class="about-label">Fraquezas</span>
                            <span class="about-value" style="text-transform: capitalize;">{", ".join(poke_data['weaknesses'])}</span>
                        </div>
                    </div>
        
                    <div id="tab-stats" class="tab-page">
                        {stats_bars_html}
                        <div class="stat-row" style="margin-top: 15px; border-top: 1px solid #f0f0f5; padding-top: 10px;">
                            <span class="stat-label">Total Base</span>
                            <span class="stat-value" style="color: #6c5ce7;">{total_stats}</span>
                        </div>
                    </div>
        
                    <div id="tab-pokedex" class="tab-page">
                        <div class="pokedex-quote">"{poke_data['pokedex_entry']}"</div>
                    </div>
        
                    <div id="tab-ia" class="tab-page">
                        <div style="font-weight: 700; color: #8e8e93; font-size: 0.85rem; margin-bottom: 10px;">TOP PREDIÇÕES DA IA</div>
                        {top5_html}
                    </div>
                </div>
            </div>
        
            <script>
                function switchTab(tabName, element) {{
                    document.querySelectorAll('.tab-item').forEach(el => el.classList.remove('active'));
                    document.querySelectorAll('.tab-page').forEach(el => el.classList.remove('active'));
                    
                    element.classList.add('active');
                    document.getElementById('tab-' + tabName).classList.add('active');
                }}
        
                function closeCard() {{
                    var btn = window.parent.document.querySelector('button[key="hidden_close_btn"]');
                    if (btn) {{
                        btn.click();
                    }} else {{
                        window.parent.location.reload();
                    }}
                }}
            </script>
            </body>
            </html>
            """
            
        
        components.html(component_code)
# ============================================================
# TELA: MONTAR MEU TIME
# ============================================================

if st.session_state.current_view == "team":

    st.markdown("""
        <div class="retro-pokedex-frame">
            <div class="retro-top-bar">
                <div class="retro-big-lens"></div>
                <div class="retro-title-area">
                    <span class="retro-pokedex-title">MEU TIME</span>
                    <div class="retro-pokeball-icon"></div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    with st.container(key="team-content"):

        st.button(
            "← Voltar para a Pokédex",
            key="back_from_team",
            on_click=back_to_input
        )

        st.markdown("### Monte sua equipe Pokémon")

        st.write(
            "Escolha até seis Pokémon para formar sua equipe "
            "e confira suas combinações, tipos e fraquezas!"
        )

        pokemon_names = get_gen1_pokemon_names()

        if not pokemon_names:
            st.error("Não foi possível carregar a lista da PokéAPI.")

        else:
            st.selectbox(
                "Escolha um Pokémon:",
                options=[""] + pokemon_names,
                format_func=lambda name: (
                    "Selecione um Pokémon..."
                    if name == ""
                    else name.capitalize()
                ),
                key="team_selection"
            )

            st.button(
                "＋ ADICIONAR AO TIME",
                key="add_team_pokemon",
                on_click=add_selected_pokemon,
                use_container_width=True
            )

        if st.session_state.team_message:
            st.info(st.session_state.team_message)

        st.markdown("---")

        st.markdown(
            f"### Minha equipe ({len(st.session_state.team)}/6)"
        )

        team_data = []

        for pokemon_name in st.session_state.team:
            data = fetch_pokeapi_data(pokemon_name)
            team_data.append(data)

        if not team_data:
            st.info(
                "Sua equipe está vazia. "
                "Adicione seu primeiro Pokémon!"
            )

        else:
            columns = st.columns(3)

            for i, pokemon in enumerate(team_data):

                with columns[i % 3]:

                    with st.container(
                        key=f"team-card-{i}",
                        border=True
                    ):

                        st.image(
                            pokemon["image_url"],
                            width=130
                        )

                        st.markdown(
                            f"**#{pokemon['id']:03d} "
                            f"{pokemon['name']}**"
                        )

                        translated_types = [
                            TRANSLATE_TYPES.get(
                                t, t.capitalize()
                            )
                            for t in pokemon["types"]
                        ]

                        st.caption(" / ".join(translated_types))

                        st.button(
                            "REMOVER",
                            key=f"remove_team_{i}",
                            on_click=remove_team_pokemon,
                            args=(i,),
                            use_container_width=True
                        )
# ====================================================
        # BOTÃO PARA IR PARA A ANÁLISE (EXIGE 6 POKÉMON)
        # ====================================================
        
        st.markdown("---")
        
        # Verifica se o time tem exatamente ou pelo menos 6 Pokémon
        team_count = len(st.session_state.team)
        
        if team_count < 6:
            st.warning(f"Seu time tem {team_count}/6 Pokémon. Adicione mais {6 - team_count} para desbloquear a Análise de Time e as Insígnias!")
            # Botão desativado visualmente ou impedido de avançar
            st.button("ANALISAR TIME E INSÍGNIAS (BLOQUEADO)", disabled=True, use_container_width=True)
        else:
            if st.button("ANALISAR TIME E INSÍGNIAS", use_container_width=True, key="go_to_analysis"):
                st.session_state.current_view = "team_analysis"
                st.rerun()
       

# ============================================================
# TELA 1: CÂMERA / UPLOAD
# ============================================================

if st.session_state.current_view == "input":
    
    st.markdown("""
        <div class="retro-pokedex-frame">
            <div class="retro-top-bar">
                <div class="retro-big-lens"></div>
                <div class="retro-title-area">
                    <span class="retro-pokedex-title">POKÉDEX</span>
                    <div class="retro-pokeball-icon"></div>
                </div>
            </div>
    """, unsafe_allow_html=True)
    col_cam, col_up, col_team = st.tabs(["CÂMERA", "UPLOAD", "MEU TIME"])

    camera_image = None
    uploaded_image = None

    with col_cam:
        camera_image = st.camera_input("Centralize o Pokémon")

    with col_up:
        uploaded_image = st.file_uploader(
            "Selecione a imagem do Pokémon",
            type=["jpg", "jpeg", "png"]
        )

    with col_team:
        st.markdown(
            "<h3 style='text-align:center; color:#000;'>"
            "MONTE SUA EQUIPE"
            "</h3>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<p style='text-align:center; color:#444; font-size:16px;'>"
            "Escolha até seis Pokémon para formar sua equipe "
            "e confira suas combinações, tipos e fraquezas!"
            "</p>",
            unsafe_allow_html=True
        )

        st.button(
            "ABRIR MONTAGEM DO TIME",
            key="open_team",
            on_click=open_team,
            use_container_width=True
        )
    
        

    st.markdown("""
            <div class="retro-bottom-panel">
                <div class="retro-name-type-bar">
                    <span>NOME DO POKÉMON</span>
                    <span>TIPO(S)</span>
                </div>
                <div class="retro-controls-row">
                    <div class="retro-dpad">
                        <div class="retro-dpad-cross retro-dpad-v"></div>
                        <div class="retro-dpad-cross retro-dpad-h"></div>
                    </div>
                    <div class="retro-screen-desc">
                        APONTE A CÂMERA OU ENVIE UMA FOTO PARA IDENTIFICAR O POKÉMON!
                    </div>
                    <div class="retro-action-btns">
                        <div class="retro-btn-circle btn-red"><i class="bi bi-x-lg"></i></div>
                        <div class="retro-btn-circle btn-green"><i class="bi bi-check-lg"></i></div>
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    image_source = camera_image if camera_image is not None else uploaded_image

    if image_source is not None:
        st.session_state.image_source = image_source
        st.session_state.current_view = "card"
        st.rerun()

    # ====================================================
    # ANÁLISE DA EQUIPE
    # ====================================================
elif st.session_state.current_view == "team_analysis":

    # 1. Carrega e aplica o fundo dinâmico uma única vez
    team_data_temp = [fetch_pokeapi_data(name) for name in st.session_state.team]
    
    
    team_data = team_data_temp
    
    team_types_list = []
    for p in team_data_temp:
        team_types_list.extend(p["types"])

    current_bg_url = load_pokemon_background(team_types_list) if team_types_list else bg_css_url

    st.markdown(f"""
    <style>
        html, body, .stAppViewContainer, .stApp {{
            background-image: url('{current_bg_url}') !important;
            background-size: cover !important;
            background-position: center center !important;
            background-repeat: no-repeat !important;
            background-attachment: fixed !important;
        }}
    </style>
    """, unsafe_allow_html=True)
   
    # 2. Moldura retrô da Pokédex (apenas uma vez)
    st.markdown("""
        <div class="retro-pokedex-frame">
            <div class="retro-top-bar">
                <div class="retro-big-lens"></div>
                <div class="retro-title-area">
                    <span class="retro-pokedex-title">ANÁLISE & INSÍGNIAS</span>
                    <div class="retro-pokeball-icon"></div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    with st.container(key="analysis-content"):

        st.button(
        "← Voltar para o Time",
        key="back_to_team_from_analysis",
        on_click=lambda: setattr(
            st.session_state,
            "current_view",
            "team"
        )
    )
        # 3. Início da análise de fraquezas
        weakness_counts = {}
        shared_weaknesses = {}

        if team_data:
            st.markdown("---")
            st.markdown("### Análise da equipe")

            team_types = set()
            for pokemon in team_data:
                team_types.update(pokemon["types"])

            st.markdown("#### Tipos presentes")
            translated_team_types = [TRANSLATE_TYPES.get(t, t.capitalize()) for t in sorted(team_types)]
            st.write(" • ".join(translated_team_types))

            for pokemon in team_data:
                for weakness in pokemon["weaknesses"]:
                    weakness_counts[weakness] = weakness_counts.get(weakness, 0) + 1

            shared_weaknesses = {w: c for w, c in weakness_counts.items() if c > 1}

            st.markdown("#### Fraquezas compartilhadas")
            if shared_weaknesses:
                for weakness, count in sorted(shared_weaknesses.items(), key=lambda item: item[1], reverse=True):
                    st.warning(f"{weakness}: afeta {count} Pokémon da equipe.")
            else:
                st.success("Nenhuma fraqueza compartilhada entre dois ou mais integrantes!")

        # ====================================================
        # CLASSIFICAÇÃO DO TREINADOR & INSÍGNIAS
        # ====================================================
        total_weaknesses = len(shared_weaknesses)
        badge_count = calculate_badge_count(total_weaknesses)
        current_badge = BADGES[badge_count - 1]["name"]

        st.markdown("---")
        st.markdown("## Classificação do treinador")

        with st.container(border=True):
            st.markdown("<div style='text-align:center; color:#222;'><b>INSÍGNIAS CONQUISTADAS</b></div>", unsafe_allow_html=True)
            st.markdown(f"<h1 style='text-align:center; color:#ff3b30;'>{badge_count}/8</h1>", unsafe_allow_html=True)

        if badge_count == 8:
            st.success("🏆 Parabéns! Você conquistou todas as 8 insígnias!")
        else:
            st.markdown(f"**Última conquista:** Insígnia {current_badge}")

        # Bolsa de Insígnias
        st.markdown("## Bolsa de insígnias")
        with st.container(border=True):
            for row_start in range(0, 8, 4):
                cols = st.columns(4)
                for i in range(row_start, row_start + 4):
                    badge = BADGES[i]
                    earned = i < badge_count
                    with cols[i - row_start]:
                        badge_img = load_badge_image(badge["file"], earned)
                        if badge_img is not None:
                            st.image(badge_img, use_container_width=True)
                        else:
                            st.error(f"Imagem não encontrada: {badge['file']}")
                        st.markdown(f"""<p style="text-align: center; color: {'#222' if earned else '#999'}; font-weight: bold;">{badge['name']}</p>""", unsafe_allow_html=True)
    
    
st.markdown("""
<style>

/* PAINEL PRINCIPAL */

.st-key-team-content {
    background-color: #ffffff !important;
    border: 4px solid #000000 !important;
    border-radius: 16px !important;
    padding: 20px !important;
    margin-top: 12px !important;
    box-shadow: 0 8px 18px rgba(0,0,0,0.4) !important;
}

/* TEXTOS */

.st-key-team-content h2,
.st-key-team-content h3 {
    color: #000000 !important;
    font-family: 'Press Start 2P', monospace !important;
    line-height: 1.8 !important;
}

.st-key-team-content p,
.st-key-team-content label {
    color: #333333 !important;
}

/* SELETOR */

.st-key-team-content [data-baseweb="select"] > div {
    background: #2d2a27 !important;
    border: 3px solid #000000 !important;
    border-radius: 9px !important;
    min-height: 48px !important;
}

.st-key-team-content [data-baseweb="select"] * {
    color: #ffffff !important;
}

/* BOTÕES */

.st-key-team-content div.stButton > button {
    background: #ff3b30 !important;
    color: #ffffff !important;
    border: 3px solid #000000 !important;
    border-radius: 9px !important;
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.65rem !important;
    font-weight: bold !important;
    box-shadow: 0 4px 0 #000000 !important;
    transition: 0.15s ease !important;
}

.st-key-team-content div.stButton > button:hover {
    background: #d92d25 !important;
    transform: translateY(2px);
    box-shadow: 0 2px 0 #000000 !important;
}

/* CARTÕES */

.st-key-team-content [class*="st-key-team-card"] {
    background: #f1f1f1 !important;
    border: 3px solid #000000 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

/* MENSAGENS */

.st-key-team-content [data-testid="stAlert"] {
    border: 2px solid #000000 !important;
    border-radius: 10px !important;
}

.st-key-team-content hr {
    border-color: #000000 !important;
}

/* Todos os títulos do painel */
.st-key-team-content h1,
.st-key-team-content h2,
.st-key-team-content h3,
.st-key-team-content h4,
.st-key-team-content h5,
.st-key-team-content h6 {
    color: #171717 !important;
}

/* Subtítulos da análise */
.st-key-team-content h4 {
    color: #222222 !important;
    font-size: 0.9rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 800 !important;
    margin-top: 14px !important;
}

/* Caixas de alerta e fraquezas */
.st-key-team-content [data-testid="stAlert"] {
    background-color: #fff0d6 !important;
    border: 2px solid #000000 !important;
    border-radius: 9px !important;
}

/* Texto dentro dos alertas */
.st-key-team-content [data-testid="stAlert"] p,
.st-key-team-content [data-testid="stAlert"] span,
.st-key-team-content [data-testid="stAlert"] div {
    color: #332719 !important;
    font-weight: 600 !important;
}

/* Legendas e informações */
.st-key-team-content [data-testid="stCaptionContainer"],
.st-key-team-content [data-testid="stCaptionContainer"] p {
    color: #555555 !important;
}

/* Texto geral */
.st-key-team-content [data-testid="stMarkdownContainer"] p {
    color: #333333 !important;
}

/* CORREÇÃO DEFINITIVA DOS AVISOS st.info() */

.st-key-team-content [data-testid="stAlert"],
.st-key-team-content [data-testid="stAlert"] *,
div[data-testid="stAlert"],
div[data-testid="stAlert"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Mantém o fundo azul original */
.st-key-team-content [data-testid="stAlert"],
div[data-testid="stAlert"] {
    background-color: #1e293b !important;
    border: 2px solid #000000 !important;
    border-radius: 12px !important;
}

/* Garante destaque da mensagem */
div[data-testid="stAlert"] p {
    color: #ffffff !important;
    font-weight: 700 !important;
}



/* =========================================
   PAINEL PRINCIPAL - MEU TIME
========================================= */

.st-key-team-content {
    background: #ffffff !important;
    border: 3px solid #080808 !important;
    border-radius: 15px !important;
    padding: 18px !important;
    margin: 10px auto !important;
    box-shadow: 0 7px 0 #080808,
                0 12px 22px rgba(0,0,0,0.35) !important;
}

/* TÍTULOS PIXELADOS */

.st-key-team-content h1,
.st-key-team-content h2,
.st-key-team-content h3 {
    font-family: 'Press Start 2P', monospace !important;
    color: #080808 !important;
    line-height: 1.7 !important;
}

.st-key-team-content h3 {
    font-size: 1.15rem !important;
    margin-top: 12px !important;
    margin-bottom: 12px !important;
}

/* TEXTOS */

.st-key-team-content p,
.st-key-team-content label {
    color: #222222 !important;
    font-family: 'Outfit', sans-serif !important;
}

/* SELETOR DE POKÉMON */

.st-key-team-content [data-baseweb="select"] > div {
    background: #292725 !important;
    border: 2px solid #080808 !important;
    border-radius: 8px !important;
    min-height: 42px !important;
}

.st-key-team-content [data-baseweb="select"] * {
    color: #ffffff !important;
}

/* BOTÕES */

.st-key-team-content div.stButton > button {
    background: #ff382e !important;
    color: #ffffff !important;
    border: 2px solid #080808 !important;
    border-radius: 8px !important;
    min-height: 42px !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 800 !important;
    font-size: 0.78rem !important;
    box-shadow: 0 3px 0 #080808 !important;
    transition: 0.15s ease !important;
}

.st-key-team-content div.stButton > button:hover {
    background: #d92820 !important;
    transform: translateY(2px);
    box-shadow: 0 1px 0 #080808 !important;
}

/* CARTÕES DOS POKÉMON */

.st-key-team-content [class*="st-key-team-card"] {
    background: #f3f3f3 !important;
    border: 2px solid #080808 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

/* MENSAGENS */

.st-key-team-content [data-testid="stAlert"] {
    background: #202c40 !important;
    border: 2px solid #080808 !important;
    border-radius: 9px !important;
}

.st-key-team-content [data-testid="stAlert"] p {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* SEPARADORES */

.st-key-team-content hr {
    border-color: #111111 !important;
    border-width: 1px !important;
    margin: 24px 0 !important;
}

</style>
""", 

unsafe_allow_html=True)



st.markdown("""
<style>

/* Container da análise */
div[class*="st-key-analysis-content"] {
    background: #ffffff !important;
    border: 4px solid #000000 !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 6px 6px 0px #000000 !important;
    color: #111111 !important;
}

/* Textos */
div[class*="st-key-analysis-content"] h1,
div[class*="st-key-analysis-content"] h2,
div[class*="st-key-analysis-content"] h3,
div[class*="st-key-analysis-content"] p,
div[class*="st-key-analysis-content"] span,
div[class*="st-key-analysis-content"] label {
    color: #111111;
}

/* Botões (Estilo Neobrutalista Vermelho) */
div[class*="st-key-analysis-content"] button {
    background-color: #ff4b4b !important; /* Vermelho vibrante */
    color: #ffffff !important;            /* Texto branco */
    border: 3px solid #000000 !important; /* Borda preta marcada */
    border-radius: 10px !important;
    box-shadow: 4px 4px 0px #000000 !important; /* Sombra sólida preta */
    font-weight: 700 !important;
    transition: all 0.1s ease !important;
}

/* Hover dos botões (Efeito de relevo ao passar o mouse) */
div[class*="st-key-analysis-content"] button:hover {
    background-color: #ff3333 !important;
    color: #ffffff !important;
    transform: translate(-2px, -2px) !important;
    box-shadow: 6px 6px 0px #000000 !important;
}

/* Efeito ao clicar no botão */
div[class*="st-key-analysis-content"] button:active {
    transform: translate(2px, 2px) !important;
    box-shadow: 2px 2px 0px #000000 !important;
}

/* Ícones dos botões */
div[class*="st-key-analysis-content"] button svg {
    fill: currentColor !important;
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)

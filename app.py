import re
import io
import math
import pandas as pd
import streamlit as st
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Job ↔ LinkedIn Profile Matcher", layout="wide")

st.title("🔎 Analisador de Aderência (Vaga ↔ Perfis LinkedIn) — Python/Streamlit")

st.markdown("""
Este app calcula a **aderência** de candidatos a uma vaga a partir de um **dataset** (CSV/JSON)
com informações já extraídas dos perfis (nome, URL, texto do perfil, habilidades, anos de experiência, escolaridade).
\n
> **Importante:** O LinkedIn® bloqueia automações/scraping; por isso, o app **não faz login nem coleta**.
> Você deve **fornecer um dataset** já preparado (por exemplo exportado manualmente ou via autorização do candidato).
""")

EDU_ORDER = {
    "fundamental": 0,
    "medio": 1,
    "técnico": 2, "tecnico": 2,
    "graduacao": 3, "graduação": 3, "bacharelado": 3, "licenciatura": 3,
    "pos": 4, "pós": 4, "especializacao": 4, "especialização": 4,
    "mestrado": 5,
    "doutorado": 6, "phd": 6,
}
EDU_LABELS = {v: k for k, v in EDU_ORDER.items()}

def normalize_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.strip().lower()
    s = re.sub(r"[^\w\s\-\+/#\.\,;]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s)
    return s

def split_skills(s: str) -> List[str]:
    if not isinstance(s, str) or not s.strip():
        return []
    parts = re.split(r"[,\;\|]+", s)
    return [normalize_text(p) for p in parts if p.strip()]

def edu_level(text: str) -> int:
    t = normalize_text(text)
    for k, v in EDU_ORDER.items():
        if k in t:
            return v
    return 3

def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def compute_similarity(job_text: str, candidate_texts: List[str]) -> List[float]:
    corpus = [job_text] + candidate_texts
    vec = TfidfVectorizer(min_df=1, max_df=0.95, ngram_range=(1,2))
    X = vec.fit_transform(corpus)
    sims = cosine_similarity(X[0], X[1:]).flatten().tolist()
    return sims

def score_candidate(
    job: Dict,
    row: pd.Series,
    job_text_vec: str,
    weights: Dict[str, float],
) -> Tuple[float, Dict]:
    skills = split_skills(row.get("skills", "")) or split_skills(row.get("habilidades", ""))
    skills_set = set(skills)
    cand_text = normalize_text(
        (row.get("raw_text") or row.get("texto") or "") + " " +
        (row.get("about") or "") + " " +
        (row.get("experience") or "") + " " +
        (row.get("resumo") or "")
    )
    exp_years = safe_float(row.get("experience_years", row.get("anos_experiencia", 0)))
    edu = edu_level(str(row.get("education_level", row.get("escolaridade", ""))))

    mand = job["mandatory"]
    desired = job["desired"]
    has_mand = [s for s in mand if s in skills_set or s in cand_text]
    missing_mand = [s for s in mand if s not in has_mand]

    desired_hits = [s for s in desired if s in skills_set or s in cand_text]
    desired_ratio = (len(desired_hits) / max(1, len(desired)))

    exp_ok = exp_years >= job["min_exp"]
    edu_ok = edu >= job["min_edu"]

    sim_placeholder = 0.0

    score = 0.0
    if missing_mand:
        score -= 50 * (len(missing_mand) / max(1, len(mand)))

    mand_cov = len(has_mand) / max(1, len(mand)) if mand else 1.0
    score += weights["mandatory"] * mand_cov * 100.0
    score += weights["desired"] * desired_ratio * 100.0
    score += weights["experience"] * (1.0 if exp_ok else max(0.0, exp_years / max(1.0, job["min_exp"])) ) * 100.0
    score += weights["education"] * (1.0 if edu_ok else max(0.0, (edu / max(1, job["min_edu"]))) ) * 100.0
    score = max(0.0, min(100.0, score))

    expl = {
        "matched_mandatory": has_mand,
        "missing_mandatory": missing_mand,
        "matched_desired": desired_hits,
        "experience_years": exp_years,
        "min_experience_required": job["min_exp"],
        "education_level_candidate": EDU_LABELS.get(edu, str(edu)),
        "education_level_required": EDU_LABELS.get(job["min_edu"], str(job["min_edu"])),
        "education_ok": edu_ok,
        "experience_ok": exp_ok,
        "similarity": sim_placeholder,
    }
    return score, expl, cand_text

with st.sidebar:
    st.header("⚙️ Pesos da pontuação")
    mandatory_w = st.slider("Obrigatórios", 0.0, 1.0, 0.40, 0.05)
    desired_w   = st.slider("Desejáveis", 0.0, 1.0, 0.20, 0.05)
    sim_w       = st.slider("Similaridade de texto", 0.0, 1.0, 0.25, 0.05)
    exp_w       = st.slider("Experiência", 0.0, 1.0, 0.10, 0.05)
    edu_w       = st.slider("Escolaridade", 0.0, 1.0, 0.05, 0.05)
    total = mandatory_w + desired_w + sim_w + exp_w + edu_w
    if abs(total - 1.0) > 1e-6:
        st.warning(f"Os pesos somam {total:.2f}. Eles serão **normalizados** para 1.0.")
    weights_raw = {
        "mandatory": mandatory_w, "desired": desired_w, "similarity": sim_w,
        "experience": exp_w, "education": edu_w,
    }
    s = sum(weights_raw.values()) or 1.0
    weights = {k: v/s for k, v in weights_raw.items()}

st.subheader("1) Descrição da Vaga")

col1, col2 = st.columns(2)
with col1:
    degree_req = st.selectbox(
        "Grau de escolaridade mínimo",
        options=list(EDU_ORDER.keys()),
        index=3,
        help="Use termos que aparecem no dataset (ex.: graduação, técnico, mestrado...)"
    )
    exp_req = st.number_input("Tempo de experiência mínimo (em anos)", min_value=0.0, value=2.0, step=0.5)
with col2:
    mandatory_skills = st.text_area("Conhecimentos **obrigatórios** (separe por vírgula)", "python, pandas", height=90)
    desired_skills   = st.text_area("Conhecimentos **desejáveis** (separe por vírgula)", "streamlit, scikit-learn, sql", height=90)

observations = st.text_area("Outras observações (texto livre)", "", help="Será utilizado para similaridade de texto.")

job_text = " ".join([mandatory_skills, desired_skills, observations])
job = {
    "min_edu": EDU_ORDER.get(degree_req, 3),
    "min_exp": float(exp_req),
    "mandatory": [s.strip().lower() for s in re.split(r"[,\;]", mandatory_skills) if s.strip()],
    "desired":   [s.strip().lower() for s in re.split(r"[,\;]", desired_skills) if s.strip()],
    "job_text": job_text.strip().lower(),
}

st.divider()

st.subheader("2) Dataset de candidatos (CSV ou JSON)")

st.markdown("""
**Campos recomendados** (case-insensitive):  
- `name` (ou `nome`)  
- `profile_url` (ou `url`)  
- `skills` (ou `habilidades`) — separado por vírgulas  
- `experience_years` (ou `anos_experiencia`)  
- `education_level` (ou `escolaridade`)  
- `raw_text` (ou `texto`) — concatenar *About*, *Experience*, *Skills*, etc.
""")

data_file = st.file_uploader("Envie o arquivo CSV/JSON", type=["csv", "json"])

if data_file is not None:
    try:
        if data_file.name.lower().endswith(".csv"):
            df = pd.read_csv(data_file)
        else:
            df = pd.read_json(data_file)
    except Exception as e:
        st.error(f"Erro ao ler arquivo: {e}")
        st.stop()

    if df.empty:
        st.warning("O arquivo está vazio.")
        st.stop()

    rename_map = {}
    for col in df.columns:
        l = col.strip().lower()
        if l in ["name", "nome"]: rename_map[col] = "name"
        elif l in ["profile_url", "url", "link"]: rename_map[col] = "profile_url"
        elif l in ["skills", "habilidades"]: rename_map[col] = "skills"
        elif l in ["experience_years", "anos_experiencia", "anos"]: rename_map[col] = "experience_years"
        elif l in ["education_level", "escolaridade"]: rename_map[col] = "education_level"
        elif l in ["raw_text", "texto", "about+exp+skills", "conteudo"]: rename_map[col] = "raw_text"
        elif l in ["about"]: rename_map[col] = "about"
        elif l in ["experience", "experiencia"]: rename_map[col] = "experience"
        elif l in ["resumo", "summary"]: rename_map[col] = "resumo"
    df = df.rename(columns=rename_map)

    st.write("Prévia do dataset:")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("3) Processar e classificar")
    if st.button("Calcular aderência"):
        rows = []
        candidate_texts = []
        prelim = []
        for idx, row in df.iterrows():
            base_score, expl, cand_text = score_candidate(job, row, job["job_text"], weights)
            prelim.append((idx, base_score, expl))
            candidate_texts.append(cand_text)

        sims = compute_similarity(job["job_text"], candidate_texts) if candidate_texts else []
        results = []
        for (idx, base_score, expl), sim in zip(prelim, sims if sims else [0.0]*len(prelim)):
            final = base_score + weights["similarity"] * sim * 100.0
            final = max(0.0, min(100.0, final))
            expl["similarity"] = float(sim)
            name = df.loc[idx].get("name", df.loc[idx].get("nome", f"candidato_{idx}"))
            url = df.loc[idx].get("profile_url", df.loc[idx].get("url", ""))
            results.append({
                "idx": idx,
                "name": name,
                "profile_url": url,
                "score": round(float(final), 2),
                "explanation": expl,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        top5 = results[:5]

        st.success("Processamento concluído!")
        st.subheader("🏆 Top 5 perfis mais aderentes")

        def reason_text(expl: Dict) -> str:
            reasons = []
            if expl["matched_mandatory"]:
                reasons.append(f"Cumpre obrigatórios: {', '.join(sorted(set(expl['matched_mandatory'])))}.")
            if expl["missing_mandatory"]:
                reasons.append(f"Faltando obrigatórios: {', '.join(sorted(set(expl['missing_mandatory'])))}.")
            if expl["matched_desired"]:
                reasons.append(f"Desejáveis presentes: {', '.join(sorted(set(expl['matched_desired'])))}.")
            reasons.append(f"Experiência: {expl['experience_years']:.1f} anos (mínimo {expl['min_experience_required']:.1f}).")
            reasons.append(f"Escolaridade: {expl['education_level_candidate']} (req. {expl['education_level_required']}).")
            reasons.append(f"Similaridade textual: {expl['similarity']*100:.1f}%")
            return " ".join(reasons)

        top_df = pd.DataFrame([{
            "Nome": r["name"],
            "URL": r["profile_url"],
            "Aderência (%)": r["score"],
            "Motivo": reason_text(r["explanation"]),
        } for r in top5])

        st.dataframe(top_df, use_container_width=True)

        st.subheader("📊 Resultados completos")
        full_df = pd.DataFrame([{
            "Nome": r["name"],
            "URL": r["profile_url"],
            "Aderência (%)": r["score"],
            "Cumpre obrigatórios": ", ".join(sorted(set(r["explanation"]["matched_mandatory"]))),
            "Faltando obrigatórios": ", ".join(sorted(set(r["explanation"]["missing_mandatory"]))),
            "Desejáveis presentes": ", ".join(sorted(set(r["explanation"]["matched_desired"]))),
            "Anos de Experiência": r["explanation"]["experience_years"],
            "Escolaridade (cand.)": r["explanation"]["education_level_candidate"],
            "Similaridade (%)": round(r["explanation"]["similarity"]*100.0, 1),
        } for r in results]).sort_values("Aderência (%)", ascending=False)

        st.dataframe(full_df, use_container_width=True)

        out_csv = full_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Baixar CSV com resultados", data=out_csv, file_name="resultados_aderencia.csv", mime="text/csv")

else:
    st.info("Envie um CSV/JSON de candidatos para continuar.")
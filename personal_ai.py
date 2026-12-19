"""
Personal AI Assistant - single file version
-------------------------------------------
Fine-tunes Qwen2.5-0.5B-Instruct with LoRA on Yuvedha's resume Q&A data,
then lets you chat with it in the terminal or in a Gradio web UI.

Install once:
    pip install torch transformers peft gradio

Usage:
    python personal_ai.py            # train if no adapter exists, then open the web UI
    python personal_ai.py --train    # force (re)training, then open the web UI
    python personal_ai.py --chat     # terminal chat instead of the web UI
"""

import argparse
import gc
import json
import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "personal_adapter"
DATA_FILE = "personal_data.jsonl"

# ---------------------------------------------------------------------------
# Training data (instruction / input / output)
# ---------------------------------------------------------------------------
DATA = [
    {
        "instruction": "Who is Yuvedha A?",
        "input": "",
        "output": "Yuvedha A is a B.E. Computer Science and Engineering (AI & ML) student and fresher from Coimbatore, Tamil Nadu, with a strong interest in artificial intelligence, machine learning and web development."
    },
    {
        "instruction": "What is your name?",
        "input": "",
        "output": "My name is Yuvedha A."
    },
    {
        "instruction": "Where is Yuvedha from?",
        "input": "",
        "output": "Yuvedha is based in Coimbatore, Tamil Nadu."
    },
    {
        "instruction": "How can I contact Yuvedha?",
        "input": "",
        "output": "You can email Yuvedha at yuvedhaarulraj@gmail.com or call 8807477934. She is also on LinkedIn (https://www.linkedin.com/in/yuvedha-a-3781a7375) and GitHub (https://github.com/yuvedhaarulraj05)."
    },
    {
        "instruction": "What is Yuvedha's email address?",
        "input": "",
        "output": "Yuvedha's email address is yuvedhaarulraj@gmail.com."
    },
    {
        "instruction": "What is Yuvedha's phone number?",
        "input": "",
        "output": "Yuvedha's phone number is 8807477934."
    },
    {
        "instruction": "What is Yuvedha's GitHub profile?",
        "input": "",
        "output": "Yuvedha's GitHub profile is https://github.com/yuvedhaarulraj05."
    },
    {
        "instruction": "What is Yuvedha's LinkedIn profile?",
        "input": "",
        "output": "Yuvedha's LinkedIn profile is https://www.linkedin.com/in/yuvedha-a-3781a7375."
    },
    {
        "instruction": "Give a professional summary of Yuvedha.",
        "input": "",
        "output": "Yuvedha A is a B.E. CSE (AI & ML) student (fresher) with a CGPA of 8.92 and a strong interest in AI, machine learning and web development. She is skilled in Python, Java, C++, React.js and MongoDB, has built academic web projects using HTML, CSS, JavaScript and the Leaflet API, won the AlgoRush Hackathon, and led a machine learning project team."
    },
    {
        "instruction": "What is Yuvedha studying?",
        "input": "",
        "output": "Yuvedha is pursuing B.E. Computer Science and Engineering (AI & ML) from 2024 to 2028 at Kathir College of Engineering."
    },
    {
        "instruction": "Which college does Yuvedha study in?",
        "input": "",
        "output": "Yuvedha studies at Kathir College of Engineering."
    },
    {
        "instruction": "What is Yuvedha's CGPA?",
        "input": "",
        "output": "Yuvedha's CGPA is 8.92 in B.E. Computer Science and Engineering (AI & ML)."
    },
    {
        "instruction": "When will Yuvedha graduate?",
        "input": "",
        "output": "Yuvedha's B.E. programme runs from 2024 to 2028, so she is expected to graduate in 2028."
    },
    {
        "instruction": "What are Yuvedha's school details?",
        "input": "",
        "output": "Yuvedha completed her HSC (Class XII) and SSLC (Class X) at Migros Kids Matriculation Higher Secondary School, scoring 80% in HSC and 75% in SSLC."
    },
    {
        "instruction": "What was Yuvedha's HSC percentage?",
        "input": "",
        "output": "Yuvedha scored 80% in HSC (Class XII) at Migros Kids Matriculation Higher Secondary School."
    },
    {
        "instruction": "What was Yuvedha's SSLC percentage?",
        "input": "",
        "output": "Yuvedha scored 75% in SSLC (Class X) at Migros Kids Matriculation Higher Secondary School."
    },
    {
        "instruction": "What programming languages does Yuvedha know?",
        "input": "",
        "output": "Yuvedha knows Python, Java and C++."
    },
    {
        "instruction": "What are Yuvedha's technical skills?",
        "input": "",
        "output": "Languages: Python, Java, C++. Web development: React.js, MongoDB, HTML, CSS, JavaScript. Libraries and APIs: Leaflet API. Tools: Git and GitHub."
    },
    {
        "instruction": "Which web technologies does Yuvedha use?",
        "input": "",
        "output": "Yuvedha works with React.js, MongoDB, HTML, CSS and JavaScript."
    },
    {
        "instruction": "Does Yuvedha know Git?",
        "input": "",
        "output": "Yes, Yuvedha uses Git and GitHub as her version control tools."
    },
    {
        "instruction": "What are Yuvedha's areas of interest?",
        "input": "",
        "output": "Yuvedha's areas of interest are Artificial Intelligence, Machine Learning and UI/UX."
    },
    {
        "instruction": "What projects has Yuvedha built?",
        "input": "",
        "output": "Yuvedha has built two projects: a Fuel / EV Station Finder (HTML, CSS, JavaScript, Leaflet API) and a Quiz Generator (HTML, UI/UX)."
    },
    {
        "instruction": "Tell me about the Fuel / EV Station Finder project.",
        "input": "",
        "output": "The Fuel / EV Station Finder is a web-based application that helps users locate fuel stations and electric vehicle charging stations. It is built with HTML, CSS, JavaScript and the Leaflet API for maps."
    },
    {
        "instruction": "Which technologies were used in the Fuel / EV Station Finder?",
        "input": "",
        "output": "HTML, CSS, JavaScript and the Leaflet API."
    },
    {
        "instruction": "Tell me about the Quiz Generator project.",
        "input": "",
        "output": "The Quiz Generator is a quiz-generation project built with HTML and a focus on UI/UX, delivering a simple and user-friendly quiz interface."
    },
    {
        "instruction": "Has Yuvedha done any internship?",
        "input": "",
        "output": "Yes, Yuvedha completed a 4-week internship at InternPe."
    },
    {
        "instruction": "Where did Yuvedha intern?",
        "input": "",
        "output": "Yuvedha interned at InternPe for 4 weeks."
    },
    {
        "instruction": "Has Yuvedha won any hackathon?",
        "input": "",
        "output": "Yes, Yuvedha is a winner of the AlgoRush Hackathon."
    },
    {
        "instruction": "What leadership experience does Yuvedha have?",
        "input": "",
        "output": "Yuvedha has served as the team lead for a machine learning project, and she is known for a collaborative approach to problem-solving."
    },
    {
        "instruction": "What workshops has Yuvedha attended?",
        "input": "",
        "output": "Yuvedha has attended workshops on Generative AI and Robotics."
    },
    {
        "instruction": "What achievements does Yuvedha have?",
        "input": "",
        "output": "Yuvedha won the AlgoRush Hackathon, led a machine learning project team, completed a 4-week internship at InternPe, and holds a CGPA of 8.92."
    },
    {
        "instruction": "Is Yuvedha a fresher?",
        "input": "",
        "output": "Yes, Yuvedha is a fresher currently pursuing her B.E. in Computer Science and Engineering (AI & ML)."
    },
    {
        "instruction": "What kind of roles is Yuvedha looking for?",
        "input": "",
        "output": "Yuvedha is a fresher with interests in artificial intelligence, machine learning, web development and UI/UX, so AI/ML and software-related roles suit her profile."
    },
    {
        "instruction": "Why should we hire Yuvedha?",
        "input": "",
        "output": "Yuvedha combines a strong academic record (CGPA 8.92) with hands-on skills in Python, Java, C++, React.js and MongoDB, hackathon-winning problem solving, machine learning team-lead experience and a collaborative approach."
    }
]


def write_data_file():
    """Create personal_data.jsonl next to this script if it does not exist."""
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            for row in DATA:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Created {DATA_FILE} with {len(DATA)} examples.")


def load_data():
    """Use personal_data.jsonl if present (so you can edit it), else the built-in data."""
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        print(f"Loaded {len(rows)} examples from {DATA_FILE}")
        return rows
    return DATA


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train():
    write_data_file()
    rows = load_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on:", device)
    if device == "cpu":
        print("No GPU found. Training on CPU works but is slower (a few minutes to ~20 minutes).")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    tokenized = []
    for row in rows:
        user_text = row["instruction"]
        if row.get("input"):
            user_text += "\n" + row["input"]
        msgs = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": row["output"]},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False)
        enc = tok(text, truncation=True, max_length=256)
        tokenized.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    print(len(tokenized), "examples ready")

    model_dtype = torch.float16 if device == "cuda" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=model_dtype, low_cpu_mem_usage=True
    ).to(device)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="training_output",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=8,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",
        fp16=(device == "cuda"),
        use_cpu=(device == "cpu"),
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )
    trainer.train()

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    print(f"Saved adapter to ./{ADAPTER_DIR}")
    del trainer, model
    gc.collect()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
_tok = None
_model = None


def load_model():
    global _tok, _model
    if _model is not None:
        return
    _tok = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    _model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    _model.eval()
    print("Model loaded.")


def ask(question, max_new_tokens=150):
    load_model()
    msgs = [{"role": "user", "content": question}]
    inputs = _tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    with torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
    return _tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def terminal_chat():
    load_model()
    print("\nType 'exit' to stop.\n")
    while True:
        q = input("Ask a question: ").strip()
        if q.lower() == "exit":
            break
        if q:
            print("Answer:", ask(q), "\n")


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.hero-banner {
    background: linear-gradient(135deg, #1e293b 0%, #312e81 55%, #4f46e5 100%);
    color: #f8fafc !important;
    padding: 24px 28px;
    border-radius: 16px;
    margin-bottom: 16px;
    box-shadow: 0 10px 25px -5px rgba(49, 46, 129, 0.25);
}
.hero-banner h1, .hero-banner p, .hero-banner a {
    color: #f8fafc !important;
    margin: 0;
}
.hero-top {
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
}
.hero-avatar {
    width: 56px;
    height: 56px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.5px;
    flex-shrink: 0;
}
.hero-title {
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
}
.hero-subtitle {
    font-size: 0.95rem !important;
    opacity: 0.9;
    margin-top: 4px !important;
}
.hero-links {
    display: flex;
    gap: 10px;
    margin-top: 14px;
    flex-wrap: wrap;
}
.hero-pill {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    font-size: 0.85rem;
    font-weight: 500;
    text-decoration: none !important;
    transition: background 0.15s ease;
}
.hero-pill:hover {
    background: rgba(255, 255, 255, 0.25);
}
.profile-card {
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 14px;
    padding: 18px;
    background: rgba(248, 250, 252, 0.04);
}
.profile-section-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.7;
    margin: 14px 0 8px 0;
}
.profile-section-title:first-child {
    margin-top: 0;
}
.skill-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.skill-tag {
    font-size: 0.8rem;
    padding: 4px 10px;
    border-radius: 8px;
    background: rgba(79, 70, 229, 0.12);
    border: 1px solid rgba(79, 70, 229, 0.25);
    font-weight: 500;
}
.stat-row {
    font-size: 0.9rem;
    line-height: 1.5;
}
.ui-footer {
    text-align: center;
    opacity: 0.7;
    font-size: 0.82rem;
    margin-top: 10px;
}
"""

HERO_HTML = """
<div class="hero-banner">
  <div class="hero-top">
    <div class="hero-avatar">YA</div>
    <div>
      <h1 class="hero-title">Yuvedha A — Personal AI Assistant</h1>
      <p class="hero-subtitle">B.E. CSE (AI &amp; ML) · Kathir College of Engineering · Coimbatore, Tamil Nadu</p>
    </div>
  </div>
  <div class="hero-links">
    <a class="hero-pill" href="https://www.linkedin.com/in/yuvedha-a-3781a7375" target="_blank">LinkedIn</a>
    <a class="hero-pill" href="https://github.com/yuvedhaarulraj05" target="_blank">GitHub</a>
    <a class="hero-pill" href="mailto:yuvedhaarulraj@gmail.com">yuvedhaarulraj@gmail.com</a>
  </div>
</div>
"""

PROFILE_HTML = """
<div class="profile-card">
  <div class="profile-section-title">Education</div>
  <div class="stat-row">
    <strong>B.E. CSE (AI &amp; ML)</strong> (2024–2028)<br>
    Kathir College of Engineering · <strong>CGPA: 8.92</strong>
  </div>

  <div class="profile-section-title">Technical Skills</div>
  <div class="skill-tags">
    <span class="skill-tag">Python</span>
    <span class="skill-tag">Java</span>
    <span class="skill-tag">C++</span>
    <span class="skill-tag">React.js</span>
    <span class="skill-tag">MongoDB</span>
    <span class="skill-tag">HTML / CSS / JS</span>
    <span class="skill-tag">Leaflet API</span>
    <span class="skill-tag">Git &amp; GitHub</span>
  </div>

  <div class="profile-section-title">Highlights</div>
  <div class="stat-row">
    • <strong>Winner</strong> — AlgoRush Hackathon<br>
    • <strong>Team Lead</strong> — ML Project<br>
    • <strong>Intern</strong> — InternPe (4 weeks)<br>
    • <strong>Projects</strong> — Fuel / EV Station Finder, Quiz Generator
  </div>
</div>
"""

FOOTER = """
<div class="ui-footer">
  Powered by <strong>Qwen2.5-0.5B-Instruct</strong> fine-tuned with LoRA on Yuvedha's resume Q&amp;A data.
  Verify important details directly with the resume.
</div>
"""


def web_ui():
    import gradio as gr

    load_model()

    def respond(message, history, max_tokens):
        # Fine-tuned on single Q&A pairs, so each question is answered independently.
        return ask(message, max_tokens)

    with gr.Blocks(title="Yuvedha A — Personal AI Assistant") as demo:
        gr.HTML(HERO_HTML)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                gr.HTML(PROFILE_HTML)
            with gr.Column(scale=2, min_width=420):
                gr.ChatInterface(
                    fn=respond,
                    additional_inputs=[
                        gr.Slider(50, 300, value=150, step=10, label="Max answer length")
                    ],
                    additional_inputs_accordion=gr.Accordion("Generation Settings", open=False),
                    examples=[
                        ["Who is Yuvedha A?", 150],
                        ["What is Yuvedha's CGPA?", 150],
                        ["What programming languages does Yuvedha know?", 150],
                        ["What projects has Yuvedha built?", 150],
                        ["Has Yuvedha won any hackathon?", 150],
                        ["How can I contact Yuvedha?", 150],
                    ],
                )
        gr.HTML(FOOTER)

    try:
        demo.launch(theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"), css=CUSTOM_CSS)
    except TypeError:
        demo.launch()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="force (re)training")
    parser.add_argument("--chat", action="store_true", help="terminal chat instead of web UI")
    opts = parser.parse_args()

    if opts.train or not os.path.isdir(ADAPTER_DIR):
        train()
    else:
        print(f"Found ./{ADAPTER_DIR}, skipping training (use --train to retrain).")

    if opts.chat:
        terminal_chat()
    else:
        web_ui()

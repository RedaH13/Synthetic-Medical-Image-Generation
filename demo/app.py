import gradio as gr
from config import CLASS_NAMES
from inference import generate_images


def on_generate(model_name, class_name, n_images, seed):
    seed_val = None if seed == -1 else int(seed)
    return generate_images(model_name, class_name, int(n_images), seed_val)


with gr.Blocks(title="DermaMNIST — Images médicales synthétiques") as demo:
    gr.Markdown(
        "# Images médicales synthétiques (DermaMNIST 128×128)\n"
        "*Démonstration de recherche uniquement — ne pas utiliser pour un diagnostic clinique.*"
    )
    with gr.Row():
        model_choice = gr.Radio(["CVAE", "cGAN"], value="CVAE", label="Modèle")
        class_choice = gr.Dropdown(CLASS_NAMES, value="dermatofibroma", label="Classe")
        n_slider = gr.Slider(1, 6, value=4, step=1, label="Nombre d'images")
        seed_input = gr.Number(value=-1, precision=0, label="Seed (-1 = aléatoire)")

    btn = gr.Button("Générer", variant="primary")
    gallery = gr.Gallery(label="Images générées (filigranées)", columns=3, height="auto")

    btn.click(
        fn=on_generate,
        inputs=[model_choice, class_choice, n_slider, seed_input],
        outputs=gallery,
    )

if __name__ == "__main__":
    demo.launch()
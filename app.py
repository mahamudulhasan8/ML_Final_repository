import gradio as gr
import pickle
import numpy as np
with open('final_model.pkl', 'rb') as file:
    model = pickle.load(file)
def predict_diabetes(
    pregnancies, glucose, blood_pressure, skin_thickness,
    insulin, bmi, dpf, age
):
    import pandas as pd

    data = pd.DataFrame([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, dpf, age
    ]], columns=[
        'Pregnancies','Glucose','BloodPressure','SkinThickness',
        'Insulin','BMI','DiabetesPedigreeFunction','Age'
    ])

    pred = model.predict(data)[0]
    return "Diabetes Detected" if pred == 1 else "No Diabetes Detected"
# interface

app = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Blood Pressure"),
        gr.Number(label="Skin Thickness"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Diabetes Pedigree Function"),
        gr.Number(label="Age")
    ],
    outputs=gr.Textbox(label="Prediction Result"),
    title="Diabetes Prediction System",
    description="Enter patient medical information to predict diabetes risk"
)
# launch
app.launch(share=True)
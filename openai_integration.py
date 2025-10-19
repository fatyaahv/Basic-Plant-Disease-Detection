import openai
import os
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

def generate_disease_info(disease_name, plant_name):
    prompt = f"""
    Bitki hastalık teşhis sistemine göre:
    - Bitki: {plant_name}
    - Hastalık: {disease_name}

    Bu hastalığın ne olduğunu, sebebini ve bitkiye nasıl zarar verdiğini 3-5 satırda açıkla. Açıklamayı sade, teknik ama çiftçinin anlayabileceği şekilde yaz. Türkçe yaz.
    """
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    return response["choices"][0]["message"]["content"]

def generate_solution(disease_name, plant_name):
    prompt = f"""
    Türkiye'deki bir çiftçi, bitkisinde şu hastalığı fark etti:
    - Bitki: {plant_name}
    - Hastalık: {disease_name}

    Bu hastalığı tedavi etmek için adım adım uygulanabilir bir çözüm önerisi yaz. 
    Tarımsal uygulamalar, ilaç kullanımı (varsa), doğal önlemler ve korunma yöntemlerine yer ver. Türkçe yaz.
    """
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.8
    )
    return response["choices"][0]["message"]["content"]

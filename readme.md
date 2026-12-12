# Орбита · Поддержка студентов
## Запуск на Windows в PowerShell
1) git clone https://github.com/Husab-connect/Orbita_CatBoost.git

2)cd Orbita_CatBoost

3)py -m venv .venv

4)Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

5).\.venv\Scripts\Activate.ps1

6)python -m pip install -r requirements.txt

7)python train.py

8)python -m streamlit run app.py

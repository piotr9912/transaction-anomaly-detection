# Pulse — laboratorium wykrywania anomalii

## Najpierw otwórz panel

Rozpakuj ZIP. Kliknij dwukrotnie **pulse.html** w głównym folderze. To gotowy wynik treningu. Działa lokalnie w przeglądarce bez serwera i bez instalacji. Panel jest po angielsku, aby można było go pokazać podczas rozmowy rekrutacyjnej.

1. Wybierz Random Forest. Model zgłosił 42 alerty. Wśród nich było 34 rzeczywistych anomalii w symulacji i 8 fałszywych alarmów.
2. Zmień filtr All alerts na Missed. Zobaczysz 22 anomalie pominięte przez model. Eksport CSV obejmuje wszystkie wyniki filtra.
3. Kliknij numer TX. Fioletowe paski SHAP wskazują cechy zwiększające wynik modelu, zielone go obniżają. Wartość bazowa plus wkłady cech dają końcowy wynik. To opis obliczeń modelu. Nie dowodzi przyczyny zdarzenia.
4. Przesuń próg w lewo. Sprawdź, ile anomalii udało się odzyskać i ile nowych przypadków trafiło do analityków. Reset to validation przywróci pierwotny próg.
5. Wybierz Isolation Forest. Ten model uczył się bez etykiet. Etykiety walidacyjne pomogły wybrać próg. Po kliknięciu TX zobaczysz wartości wejściowe. Objaśnienia SHAP są dostępne dla Random Forest.

## Wytrenuj modele ponownie

Uruchom start_windows.bat. Potrzebujesz 64-bitowego Pythona 3.11–3.14 i polecenia py. Pierwsze uruchomienie pobiera biblioteki. Skrypt tworzy środowisko .venv, trenuje oba modele i otwiera output/pulse.html. Pierwotny panel w głównym folderze zostaje bez zmian.

Po pierwszej instalacji możesz w terminalu PowerShell w VS Code wykonać kolejno te polecenia.

```powershell
.\.venv\Scripts\python.exe -m pulse --seed 73 --open
.\.venv\Scripts\python.exe -m pulse --history
.\.venv\Scripts\python.exe -m unittest discover -v
```

Pierwsze polecenie generuje nową próbkę, drugie pokazuje historię MLflow w konsoli, a trzecie uruchamia testy. Lokalna baza eksperymentów znajduje się w output/experiments.db. Kolejny trening zastępuje raport w output, zachowując historię eksperymentów.

## Ćwiczenie w Pythonie

W pliku pulse/train.py znajdź funkcję calibrate. Zmień parametr budget z 0.05 na 0.03. Użyj ponownie ziarna 42. Ile z 1200 transakcji walidacyjnych można teraz maksymalnie skierować do kontroli? Sprawdź w output/metrics.json pole validation.alerts i porównaj je z test.alerts. Limit obowiązuje przy wyborze progu na walidacji. Na późniejszych danych liczba alertów może być inna.

Używaj wyników do nauki. Zbiór jest fikcyjny, a etykieta anomalii nie oznacza potwierdzonego oszustwa.

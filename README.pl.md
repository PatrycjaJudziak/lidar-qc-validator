[English](README.md) | [Polski](README.pl.md)

# Walidator Jakości Klasyfikacji LiDAR (QC)

Automatyczny walidator kontroli jakości (QC) sklasyfikowanych chmur punktów LiDAR dla napowietrznych linii elektroenergetycznych względem warstwy wektorowej słupów. Narzędzie obsługuje zarówno pojedyncze linie, jak i przetwarzanie wsadowe całych projektów wieloliniowych (np. 50+ linii naraz).

## Wykonywane kontrole

1. **Obecność punktu szczytowego (`top_missing`):** Sprawdza, czy każdy słup posiada punkt szczytowy (klasa `40` lub `41`) w promieniu `TOP_RADIUS` (`4.0 m`).
2. **Zgodność klasy szczytu z geometrią (`top_wrong_class`):** Porównuje trójwymiarową gęstość środkowej sekcji chmury słupa z przypisaną klasą szczytu (kratownica `41` vs słup pojedynczy/portalowy `40`).
3. **Obecność i typ punktu podstawy (`bottom_missing`, `bottom_wrong_class`):** Weryfikuje obecność punktu podstawy odporowo-narożnej (`42`) lub przelotowej (`43`) w promieniu `BOTTOM_RADIUS` (`15.0 m`). Oczekiwany typ jest pobierany z atrybutu `pylon_type` (`ON` / `P`), a w przypadku jego braku – wyznaczany automatycznie na podstawie topologii końców linii oraz kąta załomu (`>= 3.0°` = słup odporowo-narożny).
4. **Punkty zaczepienia przewodów (`attachment_count_err`, `attachment_class_err`):** Zlicza zdeduplikowane punkty zaczepienia (`44`) w promieniu `ATTACHMENT_RADIUS` (`11.0 m`) względem dozwolonej liczby (`{3, 6}`) oraz sprawdza, czy żaden z nich nie leży na zabronionej klasie przewodów obcych/pomocniczych (`15–17`).
5. **Słupy zewnętrzne poza zakresem (`external_pylon_no_top`, `external_pylon_has_bottom`):** Grupuje chmurę słupów zewnętrznych (`46`) algorytmem DBSCAN i sprawdza, czy mają punkt szczytowy oraz czy nie wygenerowano dla nich punktu podstawy.
6. **Wersja formatu LAS (`wrong_las_version.txt`):** Wykrywa kafelki, których nagłówek ma wersję inną niż `1.4`.

## Algorytmy i obliczenia geometryczne

### 1. Kąt załomu linii (automatyczne rozróżnianie słupów ON i P)
Gdy brakuje atrybutu `pylon_type`, skrypt sortuje słupy wzdłuż dominującej osi linii ($\Delta X$ vs $\Delta Y$) i oblicza poziomy kąt odchylenia $\theta$ między dwoma sąsiednimi przęsłami ($\vec{v}_1 = P_{i-1} - P_i$ oraz $\vec{v}_2 = P_{i+1} - P_i$):

$$\theta = \left| 180^\circ - \arccos\left( \operatorname{clip}\left( \frac{\vec{v}_1 \cdot \vec{v}_2}{\|\vec{v}_1\| \|\vec{v}_2\|}, -1, 1 \right) \right) \right|$$

* **Słupy krańcowe** ($i = 0$ lub $i = n - 1$) oraz słupy o kącie załomu **$\theta \ge 3.0^\circ$** (`TURN_ANGLE_MIN`) są traktowane jako **odporowo-narożne (`ON`, oczekiwana klasa podstawy `42`)**.
* Słupy o kącie **$\theta < 3.0^\circ$** są traktowane jako **przelotowe (`P`, oczekiwana klasa podstawy `43`)**.

### 2. Rozpoznawanie wieży kratowej (gęstość 3D środkowej sekcji)
Aby zweryfikować poprawność klasy szczytu (`41` vs `40`), narzędzie wycina punkty słupa z przedziału **30%–60% jego wysokości** ($z \in [z_{\min} + 0.3h,\; z_{\min} + 0.6h]$), co eliminuje szum przy gruncie oraz poprzeczniki na górze:

1. **Odporny na punkty odstające prostopadłościan 3D (Bounding Box)** oparty na 2. i 98. percentylu:
   $$\Delta x = P_{98}(x) - P_2(x), \quad \Delta y = P_{98}(y) - P_2(y), \quad \Delta z = P_{98}(z) - P_2(z)$$
2. **Gęstość objętościowa punktów i proporcja boków**:
   $$\rho_{3\text{D}} = \frac{N_{\text{mid}}}{\Delta x \cdot \Delta y \cdot \Delta z}, \qquad r_{\text{aspect}} = \frac{\max(\Delta x, \Delta y)}{\min(\Delta x, \Delta y)}$$
3. Konstrukcja jest klasyfikowana jako **wieża kratowa (`41`)**, jeśli $\Delta x > 1.4\text{ m}$, $\Delta y > 1.4\text{ m}$, $\rho_{3\text{D}} > 2.5\text{ pkt/m}^3$ oraz $r_{\text{aspect}} < 1.8$. W przeciwnym razie traktowana jest jako **słup pojedynczy lub portalowy (`40`)**.

### 3. Indeksowanie przestrzenne i deduplikacja
* **Drzewa KD (`scipy.spatial.cKDTree`):** Zapewniają wyszukiwanie sąsiadów w czasie $O(\log N)$ w zadanych promieniach (`TOP_RADIUS = 4.0 m`, `BOTTOM_RADIUS = 15.0 m`, `ATTACHMENT_RADIUS = 11.0 m`) oraz dopasowanie każdego punktu zaczepienia (`44`) do najbliższego punktu przewodu w 3D (`14` vs zabronione `15–17`).
* **Deduplikacja zaczepień:** Punkty leżące bliżej niż `0.01 m` w XY (`round(2)`) są redukowane przed porównaniem z `ALLOWED_ATTACHMENT_COUNTS = {3, 6}`.
* **Grupowanie słupów zewnętrznych (`DBSCAN`):** Punkty słupów poza zakresem (`46`) są łączone w pojedyncze obiekty za pomocą klasteryzacji euklidesowej 2D z promieniem $\varepsilon = 6.0\text{ m}$ (`min_samples = 1`).

## Wyniki działania

* `<linia>/QC/<typ_bledu>.shp` — Punktowe warstwy Shapefile tworzone wyłącznie dla wykrytych typów błędów (gotowe do wczytania w QGIS).
* `<linia>/QC/wrong_las_version.txt` — Lista plików LAS/LAZ w wersji innej niż 1.4 (jeśli wystąpią).
* `<folder_glowny>/QC_REPORT.txt` — Zbiorczy raport tekstowy dla wszystkich sprawdzonych linii (`[OK]`, `[FIX]`, `[SKIPPED]`).

## Użycie

```bash
# Uruchomienie na wygenerowanych danych demo
python lidar_qc_validator/validate_classification.py demo_lines

# Przetwarzanie wsadowe 50+ linii jednym poleceniem
python lidar_qc_validator/validate_classification.py sciezka/do/wszystkich_linii
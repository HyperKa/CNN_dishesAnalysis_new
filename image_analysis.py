# image_analysis.py - ИСПРАВЛЕННАЯ ВЕРСИЯ
import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy import ndimage
import seaborn as sns
from typing import Dict, List, Optional, Tuple


class AdvancedFoodImageAnalyzer:
    """Продвинутый анализатор изображений еды для точного расчета калорий"""

    def __init__(self, data_path: str = None):
        self.nutrition_data = self._load_nutrition_data(data_path)
        self.feature_scaler = StandardScaler()
        self.feature_names = []

        # УЛУЧШЕННЫЕ параметры для анализа пищевой ценности
        """
        self.food_density_params = {
            'vegetables': {'calorie_density': 0.3, 'color_range': [(30, 50, 30), (90, 255, 120)]},
            'meat': {'calorie_density': 1.5, 'color_range': [(0, 0, 50), (120, 120, 255)]},
            'carbs': {'calorie_density': 1.2, 'color_range': [(150, 120, 50), (255, 255, 200)]},
            'fruits': {'calorie_density': 0.6, 'color_range': [(100, 0, 100), (255, 150, 255)]},
            'sauces': {'calorie_density': 2.0, 'color_range': [(200, 200, 200), (255, 255, 255)]}
        }
        """
        self.food_density_params = {
            'vegetables': {'calorie_density': 0.3, 'color_range': [(35, 40, 40), (85, 255, 180)]},  # Зеленые оттенки
            'meat': {'calorie_density': 1.8, 'color_range': [(0, 50, 50), (20, 200, 255)]},  # Красные/коричневые
            'carbs': {'calorie_density': 1.1, 'color_range': [(15, 20, 100), (45, 150, 255)]},
            'cheese': {'calorie_density': 2.5, 'color_range': [(0, 0, 150), (180, 100, 255)]},  # Желтые
            'sauces': {'calorie_density': 2.0, 'color_range': [(0, 0, 0), (180, 100, 100)]}  # Темные/красные
        }

    def _load_nutrition_data(self, data_path: str) -> pd.DataFrame:
        """Загрузка данных о питательной ценности"""
        data_files = [
            'data/realistic_nutrition5k.csv',
            'data/real_nutrition5k.csv',
            'data/nutrition5k_metadata.csv',
            'demo_nutrition_data.csv',
            'realistic_nutrition5k.csv'  # Добавил текущую директорию
        ]

        if data_path and os.path.exists(data_path):
            data_files.insert(0, data_path)

        for data_file in data_files:
            if os.path.exists(data_file):
                try:
                    df = pd.read_csv(data_file)
                    print(f"✅ Данные загружены из: {data_file}")
                    print(f"📊 Записей: {len(df)}, Колонок: {len(df.columns)}")
                    if len(df.columns) > 0:
                        print(f"📋 Колонки: {list(df.columns)}")
                    return df
                except Exception as e:
                    print(f"❌ Ошибка загрузки {data_file}: {e}")
                    continue  # Продолжаем пробовать другие файлы

        print("⚠️ Файлы данных не найдены, создаем минимальные данные")
        return self._create_minimal_data()  # ВАЖНО: возвращаем DataFrame, а не None

    def _create_minimal_data(self) -> pd.DataFrame:
        """Создает расширенные демо-данные"""
        data = {
            'dish_id': [f'dish_{i:03d}' for i in range(1, 101)],
            'total_calories': np.random.normal(450, 150, 100).astype(int),
            'total_mass': np.random.normal(350, 100, 100).astype(int),
            'total_fat': np.random.normal(15, 8, 100),
            'total_carb': np.random.normal(60, 20, 100),
            'total_protein': np.random.normal(25, 10, 100),
            'sugar': np.random.normal(20, 10, 100),
            'fiber': np.random.normal(5, 3, 100),
            'sodium': np.random.normal(800, 400, 100)
        }
        return pd.DataFrame(data)

    def extract_comprehensive_features(self, image_path: str) -> Dict:
        """Извлекает комплексные признаки из изображения"""
        print(f"\n🔍 КОМПЛЕКСНЫЙ АНАЛИЗ: {os.path.basename(image_path)}")

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Не удалось загрузить изображение")

        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        features = {}

        # 1. БАЗОВЫЕ ХАРАКТЕРИСТИКИ ИЗОБРАЖЕНИЯ
        features.update(self._extract_basic_features(image))

        # 2. ЦВЕТОВЫЕ ХАРАКТЕРИСТИКИ
        features.update(self._extract_color_features(image, hsv_image, lab_image))

        # 3. ТЕКСТУРНЫЕ ХАРАКТЕРИСТИКИ
        features.update(self._extract_texture_features(image))

        # 4. СЕГМЕНТАЦИЯ И ФОРМА
        features.update(self._extract_shape_segmentation_features(image, hsv_image))

        # 5. АНАЛИЗ ПИЩЕВЫХ КОМПОНЕНТОВ
        features.update(self._analyze_food_components(image, hsv_image))

        return features

    def _extract_basic_features(self, image: np.ndarray) -> Dict:
        """Извлекает базовые характеристики изображения"""
        height, width = image.shape[:2]
        area = height * width

        # Гистограмма интенсивности
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

        # Расчет текстуры для объема
        texture_complexity = self._estimate_texture_complexity(image)

        return {
            'image_width': width,
            'image_height': height,
            'image_area': area,
            'aspect_ratio': width / height if height > 0 else 0,
            'mean_intensity': np.mean(gray),
            'std_intensity': np.std(gray),
            'entropy': self._calculate_entropy(gray),
            'histogram_energy': np.sum(hist ** 2),
            'texture_complexity': texture_complexity
        }

    def _extract_color_features(self, image: np.ndarray, hsv: np.ndarray, lab: np.ndarray) -> Dict:
        """Извлекает цветовые характеристики"""
        features = {}

        # Средние значения по каналам BGR
        for j in range(3):
            channel_data = image[:, :, j]
            features[f'bgr_{j}_mean'] = np.mean(channel_data)
            features[f'bgr_{j}_std'] = np.std(channel_data)

        # Общие статистики
        features['bgr_mean'] = np.mean(image)
        features['bgr_std'] = np.std(image)

        return features

    def _extract_texture_features(self, image: np.ndarray) -> Dict:
        """Извлекает текстурные характеристики"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        features = {}

        # Градиенты и края
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)

        features.update({
            'gradient_mean': np.mean(gradient_magnitude),
            'gradient_std': np.std(gradient_magnitude),
            'edge_density': np.sum(gradient_magnitude > 50) / gradient_magnitude.size
        })

        return features

    def _extract_shape_segmentation_features(self, image: np.ndarray, hsv: np.ndarray) -> Dict:
        """Извлекает характеристики формы и сегментации"""
        # Сегментация по цвету в HSV
        mask = cv2.inRange(hsv, (0, 50, 50), (180, 255, 255))

        # Морфологические операции
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Нахождение контуров
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)

            return {
                'contour_area': area,
                'contour_perimeter': perimeter,
                'solidity': area / hull_area if hull_area > 0 else 0,
                'compactness': (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0,
                'num_contours': len(contours)
            }

        return {
            'contour_area': 0,
            'contour_perimeter': 0,
            'solidity': 0,
            'compactness': 0,
            'num_contours': 0
        }

    def _analyze_food_components(self, image: np.ndarray, hsv: np.ndarray) -> Dict:
        """Анализирует пищевые компоненты по цвету и текстуре"""
        components = {}
        total_area = image.shape[0] * image.shape[1]

        total_calorie_density = 0
        total_component_ratio = 0

        for food_type, params in self.food_density_params.items():
            lower = np.array(params['color_range'][0])
            upper = np.array(params['color_range'][1])
            mask = cv2.inRange(hsv, lower, upper)

            component_area = np.sum(mask > 0)
            component_ratio = component_area / total_area if total_area > 0 else 0

            # ОГРАНИЧИВАЕМ соотношение разумными пределами
            component_ratio = min(component_ratio, 0.8)  # Не более 80%

            components.update({
                f'{food_type}_area': component_area,
                f'{food_type}_ratio': component_ratio,
            })

            total_calorie_density += component_ratio * params['calorie_density']
            total_component_ratio += component_ratio

        # ИСПРАВЛЕНИЕ: нормализуем чтобы сумма не превышала 100%
        if total_component_ratio > 1.0:
            scale_factor = 1.0 / total_component_ratio
            for food_type in self.food_density_params.keys():
                key = f'{food_type}_ratio'
                if key in components:
                    components[key] *= scale_factor
            total_component_ratio = 1.0

        components['total_calorie_density'] = total_calorie_density
        components['food_coverage_ratio'] = total_component_ratio

        return components

    def _estimate_volume_advanced(self, image: np.ndarray, components: Dict) -> float:
        """Улучшенная оценка объема с учетом перспективы и текстуры"""
        height, width = image.shape[:2]

        # Базовый объем на основе площади
        base_volume = (components.get('image_area', width * height) / 1000) * 0.5

        # Корректировка на основе глубины (упрощенная оценка перспективы)
        depth_factor = self._estimate_depth_factor(image)

        # Корректировка на основе текстуры
        texture_complexity = components.get('texture_complexity', 0.5)

        volume = base_volume * depth_factor * (1 + texture_complexity * 0.3)

        return max(100, volume)  # Минимальный объем 100 мл

    def _estimate_depth_factor(self, image: np.ndarray) -> float:
        """Оценка фактора глубины/перспективы"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Анализ градиентов для оценки перспективы
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)

        # Более сильные градиенты по краям могут указывать на перспективу
        edge_gradient = np.mean(gradient_magnitude) if gradient_magnitude.size > 0 else 0
        depth_factor = 1.0 + min(1.0, edge_gradient / 100) * 0.5

        return depth_factor

    def _estimate_texture_complexity(self, image: np.ndarray) -> float:
        """Оценка сложности текстуры"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Дисперсия лапласиана как мера текстуры
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Нормализация
        texture_complexity = min(1.0, laplacian_var / 1000) if laplacian_var > 0 else 0.5

        return texture_complexity

    def predict_calories_advanced(self, image_path: str) -> Dict:
        """УЛУЧШЕННОЕ предсказание калорий с реалистичными значениями"""
        try:
            features = self.extract_comprehensive_features(image_path)

            # УЛУЧШЕННЫЙ расчет калорий
            calories = self._calculate_calories_improved(features)

            # Дополнительные нутриенты на основе реальных соотношений
            nutrition = self._estimate_nutrition_improved(features, calories)

            result = {
                'predicted_calories': calories,
                'features': features,
                'nutrition_breakdown': nutrition,
                'confidence_score': self._calculate_confidence_improved(features)
            }

            self._print_detailed_analysis(result, os.path.basename(image_path))
            return result

        except Exception as e:
            print(f"❌ Ошибка предсказания: {e}")
            return {}

    def _calculate_calories_improved(self, features: Dict) -> float:
        """УЛУЧШЕННЫЙ расчет калорий с реалистичными значениями"""
        # Основные факторы влияния
        volume_ml = features.get('estimated_volume', 300)
        calorie_density = features.get('total_calorie_density', 1.0)
        food_coverage = features.get('food_coverage_ratio', 0.5)

        # Корректировки на основе дополнительных признаков
        size_factor = np.sqrt(features.get('image_area', 1000000) / 1000000)
        complexity_factor = 1.0 + features.get('texture_complexity', 0) * 0.5
        color_intensity_factor = features.get('bgr_mean', 128) / 128

        # Расчет калорий (базовая формула)
        base_calories_per_ml = 1.2  # Средняя калорийность
        base_calories = volume_ml * base_calories_per_ml * calorie_density

        # Применение корректировок
        adjusted_calories = (base_calories *
                             size_factor *
                             complexity_factor *
                             color_intensity_factor *
                             food_coverage)

        # Диапазон реалистичных значений для блюд
        return max(150, min(adjusted_calories, 1200))

    def _estimate_nutrition_improved(self, features: Dict, calories: float) -> Dict:
        """УЛУЧШЕННАЯ оценка пищевой ценности для разных типов блюд"""

        # Определяем тип блюда по преобладающим компонентам
        meat_ratio = features.get('meat_ratio', 0)
        carbs_ratio = features.get('carbs_ratio', 0)
        veggies_ratio = features.get('vegetables_ratio', 0)

        # Логика определения типа блюда
        if carbs_ratio > max(meat_ratio, veggies_ratio):
            # УГЛЕВОДНОЕ БЛЮДО (макароны, рис, картофель)
            ratios = {'protein': 0.15, 'carbs': 0.70, 'fat': 0.15}
        elif meat_ratio > max(carbs_ratio, veggies_ratio):
            # МЯСНОЕ БЛЮДО
            ratios = {'protein': 0.35, 'carbs': 0.30, 'fat': 0.35}
        else:
            # СМЕШАННОЕ БЛЮДО или ОВОЩИ
            ratios = {'protein': 0.25, 'carbs': 0.50, 'fat': 0.25}

        return {
            'protein_g': calories * ratios['protein'] / 4,
            'carbs_g': calories * ratios['carbs'] / 4,
            'fat_g': calories * ratios['fat'] / 9,
            'fiber_g': max(3, calories * 0.03),
            'sugar_g': calories * ratios['carbs'] * 0.2 / 4  # Меньше сахара
        }

    def _estimate_protein_ratio(self, features: Dict) -> float:
        """Более точная оценка доли белка"""
        meat_ratio = features.get('meat_ratio', 0)
        carbs_ratio = features.get('carbs_ratio', 0)

        if carbs_ratio > 0.5:  # Если это углеводное блюдо
            return 0.15  # Макароны: ~13-15% белка
        elif meat_ratio > 0.3:  # Мясное блюдо
            return 0.35
        else:  # Смешанное блюдо
            return 0.25

    def _estimate_carbs_ratio(self, features: Dict) -> float:
        """Оценка доли углеводов"""
        carbs_ratio = features.get('carbs_ratio', 0)
        return 0.5 + carbs_ratio * 0.3

    def _estimate_fat_ratio(self, features: Dict) -> float:
        """Оценка доли жиров"""
        sauces_ratio = features.get('sauces_ratio', 0)
        meat_ratio = features.get('meat_ratio', 0)
        return 0.2 + (sauces_ratio + meat_ratio) * 0.3

    def _calculate_confidence_improved(self, features: Dict) -> float:
        """Улучшенный расчет уверенности предсказания"""
        confidence_factors = []

        # Фактор покрытия едой
        coverage = features.get('food_coverage_ratio', 0)
        confidence_factors.append(min(1.0, coverage * 1.5))

        # Фактор сложности текстуры
        texture = features.get('texture_complexity', 0)
        confidence_factors.append(min(1.0, texture))

        # Фактор определенности компонентов
        component_certainty = sum([features.get(f'{comp}_ratio', 0)
                                   for comp in ['meat', 'carbs', 'vegetables']])
        confidence_factors.append(min(1.0, component_certainty * 2))

        # Средняя уверенность
        avg_confidence = np.mean(confidence_factors) if confidence_factors else 0.5

        return min(0.95, avg_confidence)

    def _calculate_entropy(self, image: np.ndarray) -> float:
        """Рассчитывает энтропию изображения"""
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]  # Убираем нулевые значения
        return -np.sum(hist * np.log2(hist))

    def _print_detailed_analysis(self, result: Dict, image_name: str):
        """Вывод детального анализа с улучшенной информацией"""
        print(f"\n📊 ДЕТАЛЬНЫЙ АНАЛИЗ ДЛЯ: {image_name}")
        print("=" * 50)
        print(f"🔥 ПРЕДСКАЗАННЫЕ КАЛОРИИ: {result['predicted_calories']:.0f} ккал")
        print(f"🎯 УВЕРЕННОСТЬ: {result['confidence_score']:.1%}")

        nutrition = result['nutrition_breakdown']
        print("\n🍽️  ПИЩЕВАЯ ЦЕННОСТЬ:")
        print(f"   Белки: {nutrition['protein_g']:.1f}г")
        print(f"   Углеводы: {nutrition['carbs_g']:.1f}г")
        print(f"   Жиры: {nutrition['fat_g']:.1f}г")
        print(f"   Клетчатка: {nutrition['fiber_g']:.1f}г")
        print(f"   Сахар: {nutrition['sugar_g']:.1f}г")

        # Ключевые признаки
        features = result['features']
        print(f"\n🔍 КЛЮЧЕВЫЕ ПРИЗНАКИ:")
        print(f"   Объем: {features.get('estimated_volume', 0):.0f} мл")
        print(f"   Плотность калорий: {features.get('total_calorie_density', 0):.2f}")
        print(f"   Покрытие едой: {features.get('food_coverage_ratio', 0):.1%}")
        print(f"   Мясо: {features.get('meat_ratio', 0):.1%}")
        print(f"   Углеводы: {features.get('carbs_ratio', 0):.1%}")
        print(f"   Овощи: {features.get('vegetables_ratio', 0):.1%}")

    def analyze_dataset_correlations(self):
        """Анализ корреляций в датасете для улучшения модели"""
        # ДОБАВИЛ ПРОВЕРКУ НА None
        if self.nutrition_data is None or len(self.nutrition_data) < 10:
            print("⚠️ Недостаточно данных для анализа корреляций")
            return

        numeric_cols = self.nutrition_data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            print("⚠️ Недостаточно числовых колонок для анализа")
            return

        print("\n📈 АНАЛИЗ КОРРЕЛЯЦИЙ В ДАТАСЕТЕ")
        print("=" * 40)

        # Матрица корреляций
        corr_matrix = self.nutrition_data[numeric_cols].corr()

        # Корреляции с калориями
        if 'total_calories' in corr_matrix.columns:
            calorie_correlations = corr_matrix['total_calories'].sort_values(ascending=False)
            print("\n🔗 КОРРЕЛЯЦИИ С КАЛОРИЯМИ:")
            for feature, corr in calorie_correlations.items():
                if feature != 'total_calories' and abs(corr) > 0.1:
                    print(f"   {feature}: {corr:.3f}")


def main():
    """Главная функция"""
    print("🖼️ УЛУЧШЕННЫЙ АНАЛИЗАТОР ИЗОБРАЖЕНИЙ ЕДЫ")
    print("=" * 50)
    print("⚡ Теперь с реалистичными значениями калорий!")
    print("=" * 50)

    analyzer = AdvancedFoodImageAnalyzer()

    # Анализ корреляций в данных (теперь с проверкой)
    analyzer.analyze_dataset_correlations()

    # Анализ демо-изображений
    demo_dir = "data/demo_images"
    if os.path.exists(demo_dir):
        image_files = [f for f in os.listdir(demo_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if image_files:
            print(f"\n🎯 АНАЛИЗ {len(image_files)} ИЗОБРАЖЕНИЙ:")
            for image_file in image_files:
                image_path = os.path.join(demo_dir, image_file)
                analyzer.predict_calories_advanced(image_path)
        else:
            print("❌ В папке demo_images нет изображений")
    else:
        print("❌ Папка demo_images не найдена")

    print("\n✅ АНАЛИЗ ЗАВЕРШЕН!")


if __name__ == "__main__":
    main()
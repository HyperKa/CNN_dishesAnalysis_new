# image_analysis_cnn.py - ИСПРАВЛЕННАЯ ВЕРСИЯ
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


class CNNFoodAnalyzer:
    """Анализатор еды с использованием сверточной нейронной сети"""

    def __init__(self):
        self.nutrition_data = self._load_and_match_nutrition_data()
        self.model = None
        self.img_size = (224, 224)

    def _load_and_match_nutrition_data(self):
        """Загрузка и сопоставление данных с имеющимися изображениями"""
        # Сначала проверим какие изображения есть
        demo_images_dir = "data/demo_images"
        if not os.path.exists(demo_images_dir):
            print("❌ Папка data/demo_images не найдена")
            return pd.DataFrame()

        image_files = [f for f in os.listdir(demo_images_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if not image_files:
            print("❌ В папке нет изображений")
            return pd.DataFrame()

        print(f"📸 Найдено изображений: {image_files}")

        # Создаем датасет на основе имеющихся изображений
        data = []
        for img_file in image_files:
            dish_id = os.path.splitext(img_file)[0]

            # Присваиваем реалистичные значения для каждого блюда
            nutrition_values = self._get_nutrition_values(dish_id)

            data.append({
                'dish_id': dish_id,
                'total_calories': nutrition_values['calories'],
                'total_protein': nutrition_values['protein'],
                'total_fat': nutrition_values['fat'],
                'total_carb': nutrition_values['carbs'],
                'total_mass': nutrition_values['mass']
            })

        df = pd.DataFrame(data)
        print(f"✅ Создан датасет для {len(df)} изображений")
        return df

    def _get_nutrition_values(self, dish_id):
        """Возвращает реалистичные значения питания для блюда"""
        dish_lower = dish_id.lower()

        if 'borsh' in dish_lower:
            return {'calories': 250, 'protein': 15, 'fat': 8, 'carbs': 30, 'mass': 350}
        elif 'cesar' in dish_lower:
            return {'calories': 350, 'protein': 25, 'fat': 20, 'carbs': 15, 'mass': 300}
        elif 'makaroni' in dish_lower:
            return {'calories': 450, 'protein': 15, 'fat': 10, 'carbs': 80, 'mass': 400}
        elif 'varenie' in dish_lower:
            return {'calories': 200, 'protein': 5, 'fat': 2, 'carbs': 45, 'mass': 250}
        elif 'flotski' in dish_lower:
            return {'calories': 400, 'protein': 20, 'fat': 15, 'carbs': 50, 'mass': 350}
        elif 'apple' in dish_lower:
            return {'calories': 95, 'protein': 0.5, 'fat': 0.3, 'carbs': 25, 'mass': 180}
        else:
            # Значения по умолчанию для неизвестных блюд
            return {'calories': 300, 'protein': 15, 'fat': 10, 'carbs': 40, 'mass': 300}

    def create_cnn_model(self, input_shape=(224, 224, 3)):
        """Создание CNN модели"""
        model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dense(5, activation='linear')
        ])

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        return model

    def load_and_preprocess_images(self):
        """Загрузка и предобработка изображений"""
        if self.nutrition_data is None or len(self.nutrition_data) == 0:
            return None, None

        images = []
        targets = []

        demo_images_dir = "data/demo_images"

        for _, row in self.nutrition_data.iterrows():
            dish_id = row['dish_id']
            image_path = os.path.join(demo_images_dir, f"{dish_id}.jpg")

            # Пробуем разные расширения
            if not os.path.exists(image_path):
                image_path = os.path.join(demo_images_dir, f"{dish_id}.png")
            if not os.path.exists(image_path):
                image_path = os.path.join(demo_images_dir, f"{dish_id}.jpeg")
            if not os.path.exists(image_path):
                print(f"⚠️ Изображение для {dish_id} не найдено")
                continue

            image = self._load_and_preprocess_image(image_path)
            if image is not None:
                images.append(image)
                target = [
                    row['total_calories'],
                    row['total_protein'],
                    row['total_fat'],
                    row['total_carb'],
                    row['total_mass']
                ]
                targets.append(target)
                print(f"✅ Загружено: {dish_id}")

        print(f"Итого загружено: {len(images)} изображений")
        return np.array(images), np.array(targets)

    def _load_and_preprocess_image(self, image_path):
        """Загрузка и предобработка изображения"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None

            image = cv2.resize(image, self.img_size)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype('float32') / 255.0

            return image
        except Exception as e:
            print(f"❌ Ошибка загрузки {image_path}: {e}")
            return None

    def train_model(self, images, targets, test_size=0.3, epochs=100):
        """Обучение модели"""
        if images is None or len(images) < 2:
            print("❌ Недостаточно данных для обучения")
            return None

        # Для маленьких датасетов используем кросс-валидацию или все данные для обучения
        if len(images) <= 4:
            print("🔧 Маленький датасет - используем все данные для обучения")
            X_train, y_train = images, targets
            X_test, y_test = images[:1], targets[:1]  # Одно изображение для теста
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                images, targets, test_size=test_size, random_state=42
            )

        print(f"Обучающая выборка: {X_train.shape[0]} изображений")
        print(f"Тестовая выборка: {X_test.shape[0]} изображений")

        self.model = self.create_cnn_model()

        # Callbacks для предотвращения переобучения
        callbacks = [
            keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=10, factor=0.5)
        ]

        print("Начало обучения...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=min(4, len(X_train)),  # Маленький batch size
            callbacks=callbacks,
            verbose=1
        )

        return history

    def predict_nutrition(self, image_path):
        """Предсказание пищевой ценности"""
        if self.model is None:
            return self._basic_nutrition_estimation(image_path)

        image = self._load_and_preprocess_image(image_path)
        if image is None:
            return None

        prediction = self.model.predict(np.array([image]), verbose=0)[0]

        return {
            'calories': max(50, prediction[0]),
            'protein': max(0, prediction[1]),
            'fat': max(0, prediction[2]),
            'carbs': max(0, prediction[3]),
            'mass': max(50, prediction[4])
        }

    def _basic_nutrition_estimation(self, image_path):
        """Базовая оценка"""
        image = cv2.imread(image_path)
        if image is None:
            return None

        height, width = image.shape[:2]
        area = height * width
        size_factor = area / (500 * 500)

        return {
            'calories': 400 * size_factor,
            'protein': 15 * size_factor,
            'fat': 10 * size_factor,
            'carbs': 40 * size_factor,
            'mass': 300 * size_factor
        }


def main():
    """Главная функция"""
    print("🧠 ПРАКТИЧЕСКИЙ CNN АНАЛИЗАТОР ЕДЫ")
    print("=" * 50)

    analyzer = CNNFoodAnalyzer()

    # Загрузка и подготовка данных
    print("\n📥 Загрузка изображений...")
    images, targets = analyzer.load_and_preprocess_images()

    if images is not None and len(images) >= 2:
        print(f"🎯 Обучение на {len(images)} изображениях...")
        history = analyzer.train_model(images, targets, epochs=50)

        if history is not None:
            analyzer.model.save('food_model.h5')
            print("💾 Модель сохранена")

            # Тестирование на всех изображениях
            print("\n🔍 РЕЗУЛЬТАТЫ ОБУЧЕНИЯ:")
            demo_dir = "data/demo_images"
            for img_file in os.listdir(demo_dir):
                if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(demo_dir, img_file)
                    result = analyzer.predict_nutrition(img_path)

                    if result:
                        print(f"\n📊 {img_file}:")
                        print(f"   🔥 Калории: {result['calories']:.0f} ккал")
                        print(f"   🥩 Белки: {result['protein']:.1f} г")
                        print(f"   🥑 Жиры: {result['fat']:.1f} г")
                        print(f"   🍚 Углеводы: {result['carbs']:.1f} г")
                        print(f"   ⚖️  Масса: {result['mass']:.0f} г")
    else:
        print("❌ Недостаточно данных для обучения")


if __name__ == "__main__":
    main()
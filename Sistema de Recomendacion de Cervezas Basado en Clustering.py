import sys
import pandas as pd
from PyQt5.QtWidgets import QApplication, QTableWidgetItem, QMessageBox, QWidget, QLabel, QVBoxLayout, QLineEdit, QPushButton, QHBoxLayout, QScrollArea, QTableWidget, QComboBox
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtCore import Qt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D
from googletrans import Translator
from textblob import TextBlob
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

class BeerRecommendationApp(QWidget):
    def __init__(self, df):
        super().__init__()

        self.df = df
        self.responses = []
        self.current_question = 0
        self.setWindowTitle("Recomendador de Cervezas")
        self.setGeometry(600, 400, 600, 400)

        # Inicializar el modelo de Transformers para análisis de sentimientos
        try:
            from transformers import pipeline
            print("Cargando el modelo de Transformers...")
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="finiteautomata/beto-sentiment-analysis",
                tokenizer="finiteautomata/beto-sentiment-analysis"
            )
            print("Modelo cargado exitosamente.")
        except Exception as e:
            print(f"Error al cargar el modelo de Transformers: {e}")
            self.sentiment_analyzer = None

         # Configuración de la interfaz de usuario
        self.questions = [
            "¿Cómo te sientes?",
            "¿Con quién estás?",
            "¿Qué tipo de cerveza prefieres?",
            "¿Prefieres comenzar con algo ligero o fuerte?"
        ]
        
        self.emotions = ["Relajado", "Fiesta", "Triste", "Enojado", "Nostálgico", "Romántico"]
        self.companions = ["Solo", "Con amigos", "Con familia"]
        self.cervezas = ["Cerveza ligera", "Cerveza fuerte", "Cerveza equilibrada"]
        self.intensity = ["Ligero", "Fuerte"]

        # KMeans clustering
        self.df['Cluster'] = self.cluster_data(df)

        # Layout principal
        self.layout = QVBoxLayout()
        self.layout.setAlignment(Qt.AlignCenter)

        # Etiqueta para mensaje de bienvenida
        self.message_label = QLabel("Ingresa tu nombre:", self)
        self.message_label.setAlignment(Qt.AlignCenter)
        self.message_label.setFont(QFont("Arial", 16))
        self.layout.addWidget(self.message_label)

        # Campo para ingresar el nombre
        self.name_input = QLineEdit(self)
        self.name_input.setPlaceholderText("Ingresa tu nombre")
        self.name_input.setFont(QFont("Arial", 12))
        self.layout.addWidget(self.name_input)

        # Botón para confirmar el nombre
        self.name_button = QPushButton("Confirmar nombre", self)
        self.name_button.clicked.connect(self.set_user_name)
        self.layout.addWidget(self.name_button)

        # Botón para ingresar estado de ánimo y obtener recomendaciones
        self.mood_button = QPushButton("Recomendar según mi estado de ánimo", self)
        self.mood_button.clicked.connect(self.ask_mood)
        self.layout.addWidget(self.mood_button)

        # Botón para visualizar las cervezas
        self.view_beers_button = QPushButton("Ver Cervezas", self)
        self.view_beers_button.clicked.connect(self.show_beers)
        if hasattr(self, 'view_beers_button'):
            self.layout.addWidget(self.view_beers_button)

        # Establecer layout
        self.setLayout(self.layout)



    def cluster_data(self, df):
        """Generar los clusters usando KMeans con las respuestas del usuario"""
        # Características de las cervezas
        beer_features = df[['IBU', 'ABV', 'SRM']].dropna()


        # Añadimos las respuestas del usuario como características para todos los registros
        combined_features = beer_features.copy()

        # Agregar las respuestas del usuario(por ejemplo: 0, 1, 2, 3)
        combined_features['Estado Ánimo'] = 0  
        combined_features['Compañero'] = 0     
        combined_features['Tipo Cerveza'] = 0  
        combined_features['Intensidad'] = 0     

        # Escalar las características
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(combined_features)
        
        # Entrenar el modelo KMeans con las características escaladas
        kmeans = KMeans(n_clusters=10, random_state=42)
        kmeans.fit(features_scaled)
        
        # Guardar el modelo y el scaler
        self.kmeans_model = kmeans
        self.scaler = scaler

        # Asignar el cluster a las cervezas
        df['Cluster'] = kmeans.predict(features_scaled)

        # Graficar los clusters en 3D
        self.plot_clusters_3d(features_scaled)  # Pasar las características escaladas para PCA

        return df['Cluster']

    def plot_clusters_3d(self, features_scaled):
        """Graficar los clusters en 3D"""
        # Reducir la dimensionalidad a 3 con PCA
        pca = PCA(n_components=3)
        pca_components = pca.fit_transform(features_scaled)

        # Predicción de los clusters con el modelo KMeans
        predicted_clusters = self.kmeans_model.predict(features_scaled)

        # Graficar los puntos en 3D con los colores correspondientes a cada cluster
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        # Graficar cada punto en su respectiva posición (según los componentes PCA) y asignar color por cluster
        scatter = ax.scatter(pca_components[:, 0], pca_components[:, 1], pca_components[:, 2], 
                            c=predicted_clusters, cmap='viridis', marker='o')

        # Agregar leyenda
        legend1 = ax.legend(*scatter.legend_elements(), title="Clusters")
        ax.add_artist(legend1)

        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2")
        ax.set_zlabel("PCA Component 3")
        ax.set_title("Visualización de Clusters en 3D")

        plt.show()

    def set_user_name(self):
        """Actualizar el mensaje de bienvenida con el nombre del usuario."""
        nombre_usuario = self.name_input.text()
        if nombre_usuario:  # Verificar que el usuario haya ingresado un nombre
            self.show_welcome_message(nombre_usuario)
        else:
            self.show_welcome_message("Usuario")

    def show_welcome_message(self, nombre_usuario):
        """Mostrar el mensaje de bienvenida en la misma ventana"""
        # Limpiar el layout antes de actualizar (solo eliminar lo que es innecesario)
        for i in reversed(range(self.layout.count())):
            widget = self.layout.itemAt(i).widget()
            if widget != self.message_label:  # No borrar la etiqueta de bienvenida
                widget.deleteLater()

        # Actualizamos el mensaje de bienvenida
        self.message_label.setText(f"Bienvenido, {nombre_usuario}!")
        self.message_label.setAlignment(Qt.AlignCenter)
        self.message_label.setFont(QFont("Arial", 20))

        # Botón para continuar con las preguntas
        continue_button = QPushButton("Continuar", self)
        continue_button.setFont(QFont("Arial", 14))
        continue_button.clicked.connect(self.start_application)
        self.layout.addWidget(continue_button)
        
    def ask_mood(self):
        """Permitir al usuario ingresar un estado de ánimo libremente."""
        self.clear_layout()

        self.message_label.setText("¿Cómo te sientes hoy? Describe tu estado de ánimo:")
        self.layout.addWidget(self.message_label)

        # Campo de texto para ingresar el estado de ánimo
        self.mood_input = QLineEdit(self)
        self.mood_input.setPlaceholderText("Escribe cómo te sientes aquí...")
        self.layout.addWidget(self.mood_input)

        # Botón para procesar el estado de ánimo
        analyze_button = QPushButton("Analizar y Recomendar", self)
        analyze_button.clicked.connect(self.analyze_mood)
        self.layout.addWidget(analyze_button)

        # Botón para volver al inicio
        back_button = QPushButton("Volver al Inicio", self)
        back_button.clicked.connect(self.restart_application)
        self.layout.addWidget(back_button) 

    def map_sentiment_to_mood(self, sentiment_score, user_mood):
        """Mapear sentimiento a un estado de ánimo con mayor especificidad."""
        user_mood_lower = user_mood.lower()  # Convertir a minúsculas para facilitar las comparaciones

        if sentiment_score == "POSITIVE" or sentiment_score == "POS":
            # Analizar el contexto para decidir entre "Fiesta" o "Contento"
            if any(word in user_mood_lower for word in ["fiesta", "celebrar", "diversión", "festejo"]):
                return "Fiesta"
            elif any(word in user_mood_lower for word in ["feliz", "alegría", "contento", "satisfecho"]):
                return "Contento"
            else:
                return "Contento"  # Predeterminado

        elif sentiment_score == "NEGATIVE" or sentiment_score == "NEG":
            # Decidir entre "Triste" o "Nostálgsico"
            if any(word in user_mood_lower for word in ["recuerdo", "extraño", "nostalgia", "solía", "antes"]):
                return "Nostálgico"
            elif any(word in user_mood_lower for word in ["triste", "desesperado", "deprimido", "melancólico"]):
                return "Triste"
            else:
                return "Triste"  # Predeterminado

        elif sentiment_score == "NEUTRAL":
            # Decidir entre "Relajado" o "Neutral"
            if any(word in user_mood_lower for word in ["relajado", "tranquilo", "calmado", "sereno"]):
                return "Relajado"
            elif any(word in user_mood_lower for word in ["normal", "indiferente", "ok", "neutral"]):
                return "Neutral"
            else:
                return "Relajado"  # Predeterminado

        else:
            # Si el sentimiento no se reconoce, devolver "Neutral" como fallback
            return "Neutral"

    
    def analyze_mood(self):
        """Analizar el estado de ánimo del usuario y recomendar cervezas."""
        user_mood = self.mood_input.text().strip()
        print(f"Estado de ánimo ingresado por el usuario: {user_mood}")

        if not user_mood:
            self.mood_input.setStyleSheet("border: 2px solid red;")
            self.message_label.setText("Por favor, completa el campo de texto.")
            return
        else:
            self.mood_input.setStyleSheet("")  # Reiniciar el estilo

        # Analizar el sentimiento usando Transformers
        sentiment_result = self.sentiment_analyzer(user_mood)[0]
        print(f"Resultado del análisis de sentimiento: {sentiment_result}")

        # Mapear el sentimiento a un estado de ánimo
        sentiment_score = sentiment_result['label']
        print(f"Etiqueta de sentimiento detectada: {sentiment_score}")

        mood = self.map_sentiment_to_mood(sentiment_score, user_mood)  # Pasar el texto del usuario
        print(f"Estado de ánimo mapeado: {mood}")

        # Mostrar recomendaciones basadas en el estado de ánimo
        print("Generando recomendaciones basadas en el estado de ánimo...")
        self.show_mood_recommendations(mood)


    def show_mood_recommendations(self, mood):
        """Mostrar cervezas recomendadas según el estado de ánimo."""
        self.clear_layout()

        self.message_label.setText(f"Basado en tu estado de ánimo ({mood}), te recomendamos:")
        self.layout.addWidget(self.message_label)

        if mood == "Contento":
            # Cervezas balanceadas y refrescantes
            recommended_beers = self.df[(self.df['ABV'] > 5) & (self.df['IBU'] < 40) &
                                        (self.df['Estilo'].isin(['IPA', 'Blonde Ale']))].head(10)
        elif mood == "Fiesta":
            # Cervezas con alto ABV para celebraciones
            recommended_beers = self.df[(self.df['ABV'] > 7) & (self.df['IBU'] < 50) &
                                        (self.df['Estilo'].isin(['Double IPA', 'Strong Ale']))].head(10)
        elif mood == "Triste":
            # Cervezas reconfortantes y oscuras
            recommended_beers = self.df[(self.df['Estilo'].isin(['Porter', 'Stout'])) &
                                        (self.df['SRM'] > 20)].head(10)
        elif mood == "Nostálgico":
            # Cervezas con dulzura y complejidad
            recommended_beers = self.df[(self.df['Estilo'].isin(['Bock', 'Doppelbock'])) &
                                        (self.df['SRM'] > 20)].head(10)
        elif mood == "Relajado":
            # Cervezas ligeras y fáciles de beber
            recommended_beers = self.df[(self.df['ABV'] < 5) & (self.df['IBU'] < 20) &
                                        (self.df['Estilo'].isin(['Wheat Beer', 'Hefeweizen']))].head(10)
        elif mood == "Neutral":
            # Cervezas genéricas para cualquier momento
            recommended_beers = self.df.head(10)
        else:
            # Fallback si no hay mapeo claro
            recommended_beers = self.df.head(10)

        # Mostrar las recomendaciones
        for _, beer in recommended_beers.iterrows():
            beer_info = f"{beer['Marca']} - {beer['Estilo']} - ABV: {beer['ABV']} - IBU: {beer['IBU']} - Ciudad: {beer['Ciudad']}"
            label = QLabel(beer_info, self)
            self.layout.addWidget(label)

        # Botón para reiniciar
        restart_button = QPushButton("Reiniciar", self)
        restart_button.setFont(QFont("Arial", 14))
        restart_button.clicked.connect(self.restart_application)
        self.layout.addWidget(restart_button)

    def start_application(self):
        """Comenzar la aplicación después de la bienvenida."""
        self.responses = []
        self.current_question = 0
        self.ask_next_question()


    def mostrar_estado_animo(self):
        """Mostrar la primera pregunta sobre el estado de ánimo."""
        self.responses = []
        self.current_question = 0
        self.ask_next_question()
        
    def ask_next_question(self):
        """Mostrar la siguiente pregunta y opciones sin alterar el formato."""
        if self.current_question < len(self.questions):
            # Actualiza solo el texto de la pregunta
            question = self.questions[self.current_question]
            self.message_label.setText(question)
            self.message_label.show()

            # Elimina las opciones previas pero mantiene el mensaje principal
            for i in reversed(range(self.layout.count())):
                widget = self.layout.itemAt(i).widget()
                if widget and widget != self.message_label:
                    widget.deleteLater()

            # Define las opciones según la pregunta actual
            options = []
            if self.current_question == 0:
                options = ["Relajado", "Fiesta", "Triste", "Enojado", "Nostálgico", "Romántico"]
            elif self.current_question == 1:
                options = ["Solo", "Con amigos", "Con familia"]
            elif self.current_question == 2:
                options = ["Cerveza ligera", "Cerveza fuerte", "Cerveza equilibrada"]
            elif self.current_question == 3:
                options = ["Ligero", "Fuerte"]

            # Agrega los botones de las opciones al layout
            for option in options:
                button = QPushButton(option, self)
                button.setStyleSheet("background-color: #FFCC00; font-size: 14px; padding: 10px; border-radius: 5px;")
                button.clicked.connect(lambda checked, o=option: self.record_response(o))
                self.layout.addWidget(button)
        else:
            self.show_recommendation()


    def ask_emotion(self):
        """Mostrar las opciones de emociones."""
        self.message_label.setText("¿Cómo te sientes?")
        self.clear_layout()

        for emotion in self.emotions:
            button = QPushButton(emotion, self)
            button.setStyleSheet("background-color: #FFCC00; font-size: 14px; padding: 10px; border-radius: 5px;")
            button.clicked.connect(lambda checked, e=emotion: self.record_response(e))
            self.layout.addWidget(button)

    def ask_companion(self):
        """Mostrar las opciones de compañía."""
        self.message_label.setText("¿Con quién estás?")
        self.clear_layout()

        for companion in self.companions:
            button = QPushButton(companion, self)
            button.setStyleSheet("background-color: #FF5733; font-size: 14px; padding: 10px; border-radius: 5px;")
            button.clicked.connect(lambda checked, c=companion: self.record_response(c))
            self.layout.addWidget(button)

    def ask_beer_type(self):
        """Mostrar las opciones de tipo de cerveza."""
        self.message_label.setText("¿Qué tipo de cerveza prefieres?")
        self.clear_layout()

        for beer in self.cervezas:
            button = QPushButton(beer, self)
            button.setStyleSheet("background-color: #4CAF50; font-size: 14px; padding: 10px; border-radius: 5px;")
            button.clicked.connect(lambda checked, b=beer: self.record_response(b))
            self.layout.addWidget(button)

    def ask_intensity(self):
        """Mostrar las opciones de intensidad de cerveza."""
        self.message_label.setText("¿Prefieres comenzar con algo ligero o fuerte?")
        self.clear_layout()

        for intensity in self.intensity:
            button = QPushButton(intensity, self)
            button.setStyleSheet("background-color: #008CBA; font-size: 14px; padding: 10px; border-radius: 5px;")
            button.clicked.connect(lambda checked, i=intensity: self.record_response(i))
            self.layout.addWidget(button)

    def record_response(self, response):
        """Registrar la respuesta seleccionada y pasar a la siguiente pregunta."""
        self.responses.append(response)
        self.current_question += 1
        self.ask_next_question()

    def recommend_based_on_event(self):
        """Ajustar las recomendaciones según el estado de ánimo y la compañía."""
        if "Fiesta" in self.responses[0] and "Con amigos" in self.responses[1]:
            # Recomendar cervezas fuertes y oscuras
            recommended_beers = self.df[self.df['ABV'] > 7]
        elif "Relajado" in self.responses[0] and "Con familia" in self.responses[1]:
            # Recomendar cervezas suaves y ligeras
            recommended_beers = self.df[self.df['ABV'] < 5]

        elif "Triste" in self.responses[0] and "Solo" in self.responses[1]:
             
            recommended_beers = self.df[self.df['ABV'] > 7.5]
          
        else:
            # Recomendar cervezas equilibradas
            recommended_beers = self.df[self.df['ABV'].between(4, 6)]
        
        return recommended_beers[:10]
    
    def restart_application(self):
        """Reiniciar la aplicación al estado inicial."""
        self.responses = []
        self.current_question = 0
        self.clear_layout()  # Limpia todos los widgets del layout

        # Etiqueta para mensaje de bienvenida
        self.message_label = QLabel("Ingresa tu nombre:", self)
        self.message_label.setAlignment(Qt.AlignCenter)
        self.message_label.setFont(QFont("Arial", 16))
        self.layout.addWidget(self.message_label)

        # Restaurar la pantalla inicial con mensaje y campo de texto
        self.message_label.setText("Ingresa tu nombre:")
        self.layout.addWidget(self.message_label)

        # Crear un nuevo campo de entrada de nombre (QLineEdit)
        self.name_input = QLineEdit(self)
        self.name_input.setPlaceholderText("Ingresa tu nombre")
        self.name_input.setFont(QFont("Arial", 12))
        self.layout.addWidget(self.name_input)

        # Crear un nuevo botón para confirmar el nombre
        self.name_button = QPushButton("Confirmar nombre", self)
        self.name_button.clicked.connect(self.set_user_name)
        self.layout.addWidget(self.name_button)

        # Botón para ingresar estado de ánimo y obtener recomendaciones
        self.mood_button = QPushButton("Recomendar según mi estado de ánimo", self)
        self.mood_button.clicked.connect(self.ask_mood)
        self.layout.addWidget(self.mood_button)

        # Botón para visualizar las cervezas
        self.view_beers_button = QPushButton("Ver Cervezas", self)
        self.view_beers_button.clicked.connect(self.show_beers)
        self.layout.addWidget(self.view_beers_button)


    def clear_layout(self):
        """Eliminar todos los widgets del layout."""
        for i in reversed(range(self.layout.count())):
            widget = self.layout.itemAt(i).widget()
            if widget is not None:
                widget.deleteLater()  # Eliminar todos los widgets del layout


    def show_name_input(self):
        """Mostrar el mensaje 'Ingresa tu nombre' y el campo de texto."""
        self.message_label.setText("Ingresa tu nombre:")
        self.message_label.setAlignment(Qt.AlignCenter)
        self.message_label.setFont(QFont("Arial", 16))

        # Limpiar el layout de widgets antes de agregar los nuevos
        self.clear_layout()

        # Campo para ingresar el nombre
        self.name_input = QLineEdit(self)
        self.name_input.setPlaceholderText("Ingresa tu nombre")
        self.name_input.setFont(QFont("Arial", 12))
        self.layout.addWidget(self.name_input)

        # Botón para confirmar el nombre
        self.name_button = QPushButton("Confirmar nombre", self)
        self.name_button.clicked.connect(self.set_user_name)
        self.layout.addWidget(self.name_button)


    def show_beers(self):
        """Mostrar el dataset de cervezas en una tabla y permitir ordenar."""
        self.clear_layout()

        self.message_label.setText("Cervezas disponibles (puedes filtrar por características):")
        self.message_label.show()
        self.layout.addWidget(self.message_label)

        # ComboBox para seleccionar la característica de orden
        if not hasattr(self, 'filter_box'):
            self.filter_box = QComboBox(self)
            self.filter_box.addItems(["ABV", "IBU", "SRM", "Cluster"])
        self.filter_box.show()
        self.layout.addWidget(self.filter_box)

        # Botón para ordenar de forma ascendente
        if not hasattr(self, 'asc_button'):
            self.asc_button = QPushButton("Orden Ascendente", self)
            self.asc_button.clicked.connect(self.sort_ascending)
        self.asc_button.show()
        self.layout.addWidget(self.asc_button)

        # Botón para ordenar de forma descendente
        if not hasattr(self, 'desc_button'):
            self.desc_button = QPushButton("Orden Descendente", self)
            self.desc_button.clicked.connect(self.sort_descending)
        self.desc_button.show()
        self.layout.addWidget(self.desc_button)

        # Tabla para mostrar las cervezas
        if not hasattr(self, 'table'):
            self.table = QTableWidget(self)
            self.table.setColumnCount(len(self.df.columns))
            self.table.setHorizontalHeaderLabels(self.df.columns.tolist())
        self.update_table(self.df)
        self.table.show()
        self.layout.addWidget(self.table)

        # Botón para volver al inicio
        if not hasattr(self, 'back_button'):
            self.back_button = QPushButton("Volver al Inicio", self)
            self.back_button.clicked.connect(self.restart_application)
        self.back_button.show()
        self.layout.addWidget(self.back_button)

    def sort_ascending(self):
        """Ordenar las cervezas de forma ascendente según la característica seleccionada."""
        column = self.filter_box.currentText()
        sorted_df = self.df.sort_values(by=column, ascending=True).reset_index(drop=True)
        self.update_table(sorted_df)

    def sort_descending(self):
        """Ordenar las cervezas de forma descendente según la característica seleccionada."""
        column = self.filter_box.currentText()
        sorted_df = self.df.sort_values(by=column, ascending=False).reset_index(drop=True)
        self.update_table(sorted_df)

    def update_table(self, data):
        """Actualizar la tabla con los datos ordenados."""
        self.table.clearContents()  # Limpia los datos actuales
        self.table.setRowCount(len(data))  # Ajusta el número de filas

        for i, row in data.iterrows():
            for j, value in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(str(value)))

    def hide_widgets(self):
        """Ocultar todos los widgets excepto el mensaje principal."""
        for i in reversed(range(self.layout.count())):
            widget = self.layout.itemAt(i).widget()
            if widget is not None and widget != self.message_label:
                widget.hide()

    def clear_layout(self):
        """Ocultar todos los widgets del layout sin eliminarlos."""
        for i in reversed(range(self.layout.count())):
            widget = self.layout.itemAt(i).widget()
            if widget is not None:
                widget.hide()


    def show_recommendation(self):
        """Mostrar la recomendación basada en los clusters y respuestas del usuario."""
        # Solo mostrar recomendaciones si todas las preguntas fueron respondidas
        if len(self.responses) < 4:
            return

        # Limpiar el layout antes de mostrar las recomendaciones
        self.clear_layout()

        # Crear una área de desplazamiento para las recomendaciones
        scroll_area = QScrollArea(self)
        scroll_widget = QWidget()  # Este es el widget que contiene las recomendaciones
        scroll_layout = QVBoxLayout()  # Layout vertical para las recomendaciones

        # Llamamos a la función recommend_based_on_event para ajustar las recomendaciones
        recommended_beers = self.recommend_based_on_event()

        self.message_label.setText("Te recomendamos las siguientes cervezas:")

        # Mostrar las 5 mejores cervezas recomendadas
        for _, beer in recommended_beers.iterrows():
            beer_info = f"{beer['Marca']} - {beer['Estilo']} - ABV: {beer['ABV']} - IBU: {beer['IBU']} - Ciudad: {beer['Ciudad']}"
            
            # Crear un layout horizontal para cada cerveza (imagen y descripción)
            beer_layout = QHBoxLayout()
            
            # Cargar la imagen de la cerveza 
            beer_image = QLabel(self)
            image_path = f"imagenes/{beer['Marca']}.jpg"  
            pixmap = QPixmap(image_path)
            beer_image.setPixmap(pixmap.scaled(100, 100, Qt.KeepAspectRatio))  # Ajusta el tamaño de la imagen
            beer_layout.addWidget(beer_image)  # Agregar la imagen al layout
            
            # Crear una etiqueta con la descripción de la cerveza
            beer_description = QLabel(beer_info, self)
            beer_description.setStyleSheet("font-size: 12px; padding: 5px;")
            beer_layout.addWidget(beer_description)  # Agregar la descripción al layout
            
            # Agregar el layout horizontal al layout principal
            scroll_layout.addLayout(beer_layout)

        # Botón para reiniciar
        restart_button = QPushButton("Reiniciar", self)
        restart_button.setFont(QFont("Arial", 14))
        restart_button.clicked.connect(self.restart_application)  # Vinculamos al método de reinicio
        scroll_layout.addWidget(restart_button)

        # Configurar el widget de desplazamiento
        scroll_widget.setLayout(scroll_layout)
        scroll_area.setWidget(scroll_widget)  # Establecer el widget de contenido en el área de desplazamiento

        # Agregar el área de desplazamiento al layout principal
        self.layout.addWidget(scroll_area)

    def encode_responses(self, responses):
        """Codificar las respuestas en un vector numérico"""
        le = LabelEncoder()

        # Asegúrate de que hay suficientes respuestas
        if len(responses) < 4:
            raise ValueError("Se requieren 4 respuestas para codificar")

        emotion_encoded = le.fit_transform(self.emotions)[self.emotions.index(responses[0])]
        companion_encoded = le.fit_transform(self.companions)[self.companions.index(responses[1])]
        beer_type_encoded = le.fit_transform(self.cervezas)[self.cervezas.index(responses[2])]
        intensity_encoded = le.fit_transform(self.intensity)[self.intensity.index(responses[3])]

        return [emotion_encoded, companion_encoded, beer_type_encoded, intensity_encoded]

    def predict_cluster(self, response_vector):
        """Predecir el cluster para el vector de respuestas"""
        # Escalar el vector de respuestas
        scaled_response = self.scaler.transform([response_vector])
        return self.kmeans_model.predict(scaled_response)[0]
    

if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    import pandas as pd

    # Crear la aplicación Qt
    app = QApplication(sys.argv)
    df = pd.read_csv('Dataset_de_Cervezas_Chilenas.csv')
    window = BeerRecommendationApp(df)
    window.show()
    sys.exit(app.exec_())

🎬 Movie Recommendation System
A Movie Recommendation System built using Python, Machine Learning, and Streamlit.
It suggests movies similar to the one selected by the user by analyzing genres and fetching details like posters, ratings, and plots using the OMDb API.

🚀 Features
🎥 Recommends movies similar to the one chosen by the user
🧠 Uses TF-IDF Vectorization and Cosine Similarity for content-based filtering
🌐 Fetches movie posters, ratings, and plots via the OMDb API
💻 Interactive Streamlit web app for easy use
📊 Based on the MovieLens dataset

🧩 Tech Stack
Python 3.x
Pandas
Scikit-learn
Streamlit
Requests
OMDb API
MovieLens Dataset (ml-latest-small)

⚙️ How It Works
The app loads movie data from the MovieLens dataset.
It applies TF-IDF Vectorization to convert genres into numerical form.
Cosine Similarity is used to find movies most similar to the one selected.
The app fetches movie posters and details from the OMDb API using the IMDb ID.
Recommendations are displayed in a user-friendly interface built with Streamlit.


Run the Streamlit app:
streamlit run app.py

📘 Example
Choose your favorite movie from the dropdown list.
Click Recommend.
Instantly see 5 recommended movies with their posters, ratings, and plots.

🧠 What I Learned
Applying machine learning techniques like TF-IDF and Cosine Similarity.
Using APIs to fetch and integrate external data.
Building a complete end-to-end ML application with Streamlit.
Handling data cleaning, debugging, and UI improvements.

🔮 Future Improvements
Add user-based or hybrid recommendation models.
Include movie trailers and cast information.
Improve search accuracy using NLP-based title matching.
Deploy the app online for public use.

👩‍💻 Author
Nawal Shahid
🎓 AI / ML Enthusiast | 💡 Passionate about real-world projects with Machine Learning
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

data = pd.read_csv('spam.csv')
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not Spam','Spam'])


mess = data['Message']
cat = data['Category']

(mess_train,mess_test,cat_train,cat_test)=train_test_split(mess,cat, test_size=0.2)
cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

#creating model
model = MultinomialNB()
model.fit(features,cat_train)

#testing model
features_test = cv.transform(mess_test)

accuracy = model.score(features_test, cat_test)

#predicting new messages
def predict(message):
    message = cv.transform([message]).toarray()
    result = model.predict(message)
    return result


st.header('spam detection')
input_mess = st.text_input('Enter your message here')
if st.button("🔍 Check Message"):
    if input_mess.strip() == "":
        st.warning("⚠️ Please enter a message to check.")
    else:
        output = predict(input_mess)[0]

        if output == "Spam":
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is NOT SPAM")


st.markdown("---")
st.info(f"📊 Model Accuracy: **{accuracy * 100:.2f}%**")

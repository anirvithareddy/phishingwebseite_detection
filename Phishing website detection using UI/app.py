from flask import Flask,render_template,request

import FeatureExtraction
import pickle

app = Flask(__name__)

@app.route('/')
def index():
    return render_template("home.html")

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/getURL',methods=['GET','POST'])
def getURL():
    if request.method == 'POST':
        url = request.form['url']
        print(url)
        data = FeatureExtraction.getAttributess(url)
        print("Columns from FeatureExtraction:")
        print(data.columns)
        RFmodel = pickle.load(open('RandomForestModel.sav', 'rb'))
        data = data[[
 'Having_@_symbol',
 'Having_IP',
 'Prefix_suffix_separation',
 'Redirection_//_symbol',
 'Sub_domains',
 'URL_Length',
 'age_domain',
 'dns_record',
 'domain_registration_length',
 'http_tokens',
 'statistical_report',
 'tiny_url',
 'web_traffic'
]]

# Reorder columns to match training
        
        print("Extracted Features:")
        print(data)


        predicted_value = RFmodel.predict(data)

        if predicted_value[0] == 0:
            return render_template("home.html",
                                    result="Website is Legitimate",
                                    color="green")
        else:
            return render_template("home.html",
                           result="Warning: Website is Phishing",
                           color="red")
if __name__ == "__main__":
    app.run(debug=True)
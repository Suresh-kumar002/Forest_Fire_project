import pickle
from flask import Flask,request,jsonify,render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

app=Flask(__name__)

#import ridge regresor model and standard scaler pickel
ridge_model=pickle.load(open('models/ridge.pkl','rb'))
Standard_scaler=pickle.load(open('models/scaler.pkl','rb'))


#Rout for home page
@app.route('/')
def index():
    return render_template('home.html')


@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method=='POST':
        try:
            Temperature = float(request.form.get('Temperature', ''))
            RH = float(request.form.get('RH', ''))
            Ws = float(request.form.get('Ws', ''))
            Rain = float(request.form.get('Rain', ''))
            FFMC = float(request.form.get('FFMC', ''))
            DMC = float(request.form.get('DMC', ''))
            ISI = float(request.form.get('ISI', ''))
            classes = float(request.form.get('Classes', ''))
            Region = float(request.form.get('Region', ''))

            # ensure correct shape and transform using loaded scaler
            new_data = [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, classes, Region]]
            new_data_scaled = Standard_scaler.transform(new_data)
            result = ridge_model.predict(new_data_scaled)
            return render_template('home.html', result=result[0])
        except ValueError:
            # Input conversion failed (non-numeric or missing)
            return render_template('home.html', result='Error: please enter numeric values for all fields')
        except Exception as e:
            app.logger.exception('Prediction error')
            return render_template('home.html', result=f'Error: {str(e)}')
    else:
        return render_template('home.html')
    



if __name__=="__main__":
    app.run(host="0.0.0.0", debug=True)
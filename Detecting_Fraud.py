import os
from sklearnex import patch_sklearn
import pandas as pd
import dash
from dash import dcc, html
import plotly.express as px

# patch scikit-learn to use Intel's optimizations
patch_sklearn()

# set directory
print(os.getcwd())
os.chdir('/Users/eileen/Documents/CSS_496/ieee-fraud-detection')

# Import & Merge Datasets
## training 
train_identity = pd.read_csv('train_identity.csv')
print(f'train_identity -- row: {train_identity.shape[0]} col: {train_identity.shape[1]}')
train_transaction = pd.read_csv('train_transaction.csv')
print(f'train_transaction -- row: {train_transaction.shape[0]} col: {train_transaction.shape[1]}')
## merging two datasets
train = train_transaction.merge(right = train_identity, how = 'left', on = 'TransactionID')
print(f'train dataset -- row: {train.shape[0]} col: {train.shape[1]}')
del train_identity, train_transaction

# testing
test_identity = pd.read_csv('test_identity.csv')
print(f'test_identity -- row: {test_identity.shape[0]} col: {test_identity.shape[1]}')
test_transaction = pd.read_csv('test_transaction.csv')
print(f'test_transaction -- row: {test_transaction.shape[0]} col: {test_transaction.shape[1]}')
## merging two datasets
test = test_transaction.merge(right = test_identity, how = 'left', on = 'TransactionID')
print(f'test dataset -- row: {test.shape[0]} col: {test.shape[1]}')
del test_identity, test_transaction

#_________________________________________________________________________________________________________________________________
# Data Overview / Exploration
## missing data
print(f'{train.isnull().any().sum()} rows have missing data')
print(f'{train.columns[~train.isnull().any()]} do not have missing data')

## check features distribution
id_cols = []
for i in range (1, 39):
    id_cols.append(f'id_{str(i).zfill(2)}')

### numeric features
id_data_figs = []
for id_col in id_cols[:11]:
    fig = px.histogram(data_frame = train, x = id_col, title = f'Histogram of {id_col}')
    id_data_figs.append(fig)

### categorical features
card_1_counts = train['card1'].value_counts().reset_index()
card_1_counts.columns = ['card1', 'count']
card_1_fig = px.bar(data_frame= card_1_counts, x = 'card1', y = 'count', title = 'Bar Graph of Card1')
card_1_fig.show()

for id_col in id_cols[11:]:
    df = train[id_col].value_counts().reset_index()
    df.columns = [id_col, 'count']
    fig = px.bar(data_frame = df, x = id_col, y = 'count', title = f'Bar Graph of {id_col}')
    id_data_figs.append(fig)

addr_cols = ['addr1', 'addr2']
addr_figs = []
for addr_col in addr_cols:
    df = train[addr_col].value_counts().reset_index()
    df.columns = [addr_col, 'count']
    fig = px.bar(data_frame = df, x = addr_col, y = 'count', title = f'Bar Graph of {addr_col}')
    addr_figs.append(fig)

card_cols = []
for i in range (1, 7):
    card_cols.append(f'card{str(i)}')
card_figs = []
for card_col in card_cols:
    df = train[card_col].value_counts().reset_index()
    df.columns = [card_col, 'count']
    fig = px.bar(data_frame = df, x = card_col, y = 'count', title = f'Bar Graph of {card_col}')
    card_figs.append(fig)

m_cols = []
for i in range (1, 10):
    m_cols.append(f'M{str(i)}')
m_figs = []
for m_col in m_cols:
    df = train[m_col].value_counts().reset_index()
    df.columns = [m_col, 'count']
    fig = px.bar(data_frame = df, x = m_col, y = 'count', title = f'Bar Graph of {m_col}')
    m_figs.append(fig)

type_counts = train['DeviceType'].value_counts().reset_index()
type_counts.columns = ['DeviceType', 'count']
device_type_fig = px.bar(data_frame= type_counts, x = 'DeviceType', y = 'count', title = 'Bar Graph of Device Type')

cd_counts = train['ProductCD'].value_counts().reset_index()
cd_counts.columns = ['ProductCD', 'count']
cd_fig = px.bar(data_frame= cd_counts, x = 'ProductCD', y = 'count', title = 'Bar Graph of ProductCD')

r_email_counts = train['R_emaildomain'].value_counts().reset_index()
r_email_counts.columns = ['R_emaildomain', 'count']
r_email_fig = px.bar(data_frame= r_email_counts, x = 'R_emaildomain', y = 'count', title = 'Bar Graph of R_emaildomain')
                         
p_email_counts = train['P_emaildomain'].value_counts().reset_index()
p_email_counts.columns = ['P_emaildomain', 'count']
p_email_fig = px.bar(data_frame= p_email_counts, x = 'P_emaildomain', y = 'count', title = 'Bar Graph of P_emaildomain')   

# numeric features
num_cols = train.columns.tolist()
del_cols = id_cols + addr_cols + card_cols + m_cols + ['DeviceType', 'ProductCD', 'P_emaildomain', 'R_emaildomain']
num_cols = [col for col in num_cols if col not in del_cols]
num_data = train[num_cols]
num_figs = []
for col in num_cols:
    fig = px.histogram(data_frame = num_data, x = col, title = f'{col} Histogram')
    num_figs.append(fig)

print(num_data.columns.tolist())


# Initialize the Dash app
dashboard = dash.Dash(__name__)

# Create layout with html.Div + dcc.Graph for each figure
dashboard.layout = html.Div(
    children=[
        html.H1("My Dashboard", style={'textAlign': 'center'}),
        # ID cols
        #html.Div(
            #children=[
                #dcc.Graph(id=f'graph-{id_col}', figure=fig)
                #for id_col, fig in zip(id_cols, id_data_figs)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),

        # DeviceType
        #html.Div(
            #children= [dcc.Graph(id = 'DeviceType Graph', figure = device_type_fig)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),

        # ProductCD
        #html.Div(
            #children= [dcc.Graph(id = 'ProductCD Graph', figure = cd_fig)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),
        
        #R_/P_emaildomain
        #html.Div(
            #children= [dcc.Graph(id = 'R_emaildomain Graph', figure = r_email_fig)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),
        #html.Div(
            #children= [dcc.Graph(id = 'P_emaildomain Graph', figure = p_email_fig)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),

        #Card 1-6
        #html.Div(
            #children=[
                #dcc.Graph(id=f'{card_col} Graph', figure=fig)
                #for card_col, fig in zip(card_cols, card_figs)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),

        # Addr1/2
        #html.Div(
            #children=[
                #dcc.Graph(id=f'{addr_col} Graph', figure=fig)
                #for addr_col, fig in zip(addr_cols, addr_figs)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),

        # M1-9
        #html.Div(
            #children=[
                #dcc.Graph(id=f'{m_col} Graph', figure=fig)
                #for m_col, fig in zip(m_cols, m_figs)],
            #style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        #),

        #numeric data
        html.Div(
            children=[
                dcc.Graph(id=f'{col} Graph', figure=fig)
                for col, fig in zip(num_cols, num_figs)],
            style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '20px'}
        )
    ],
    style={'padding': '30px'}
)

if __name__ == '__main__':
    dashboard.run(debug=True, use_reloader=False)

exit()

#_________________________________________________________________________________________________________________________________
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

train.pop('DeviceInfo')
test.pop('DeviceInfo')
isFraud_train = train.pop('isFraud')
isFraud_test = test.pop('isFraud')

# Email Domain Split
train['R_emaildomain1', 'R_emaildomain2'] = train['R_emaildomain'].str.split('.', expand= True)
train['P_emaildomain1', 'P_emaildomain2'] = train['P_emaildomain'].str.split('.', expand= True)
test['R_emaildomain1', 'R_emaildomain2'] = train['R_emaildomain'].str.split('.', expand= True)
test['P_emaildomain1', 'P_emaildomain2'] = train['P_emaildomain'].str.split('.', expand= True)

# Normalization
for col in card_cols:
    train[f'Amt_{col}_mean'] = train['TransactionAmt'] / (train.groupby(by= col)['TransactionAmt'].transform('mean'))
    train[f'Amt_{col}_stdev'] = train['TransactionAmt'] / (train.groupby(by= col)['TransactionAmt'].transform('std'))

    test[f'Amt_{col}_mean'] = test['TransactionAmt'] / (test.groupby(by= col)['TransactionAmt'].transform('mean'))
    test[f'Amt_{col}_stdev'] = test['TransactionAmt'] / (test.groupby(by= col)['TransactionAmt'].transform('std'))

for col in addr_cols:
    train[f'Amt_{col}_mean'] = train['TransactionAmt'] / (train.groupby(by= col)['TransactionAmt'].transform('mean'))
    train[f'Amt_{col}_stdev'] = train['TransactionAmt'] / (train.groupby(by= col)['TransactionAmt'].transform('std'))

    test[f'Amt_{col}_mean'] = test['TransactionAmt'] / (test.groupby(by= col)['TransactionAmt'].transform('mean'))
    test[f'Amt_{col}_stdev'] = test['TransactionAmt'] / (test.groupby(by= col)['TransactionAmt'].transform('std'))

train['Amt_ProductCD_mean'] = train['TransactionAmt'] / (train.groupby(by= 'ProductCD')['TransactionAmt'].transform('mean'))
train['Amt_ProductCD_stdev'] = train['TransactionAmt'] / (train.groupby(by= 'ProductCD')['TransactionAmt'].transform('std'))
test['Amt_ProductCD_mean'] = test['TransactionAmt'] / (test.groupby(by= 'ProductCD')['TransactionAmt'].transform('mean'))
test['Amt_ProductCD_stdev'] = test['TransactionAmt'] / (test.groupby(by= 'ProductCD')['TransactionAmt'].transform('std'))

dist_cols = ['dist1', 'dist2']
for col in dist_cols:
    train[f'Dist_{col}_mean'] = train['DeviceType'] / (train.groupby(by= col)['DeviceType'].transform('mean'))
    train[f'Dist_{col}_stdev'] = train['DeviceType'] / (train.groupby(by= col)['DeviceType'].transform('std'))

    test[f'Dist_{col}_mean'] = test['DeviceType'] / (test.groupby(by= col)['DeviceType'].transform('mean'))
    test[f'Dist_{col}_stdev'] = test['DeviceType'] / (test.groupby(by= col)['DeviceType'].transform('std'))

d_cols = []
for i in range (1, 16):
    d_cols.append(f'D{i}')

for col in d_cols:
    train[f'{col}_Card2_mean'] = train[col] / (train.groupby(by= 'card2')[col].transform('mean'))
    train[f'{col}_Card2_mean'] = train[col] / (train.groupby(by= 'card2')[col].transform('std'))

    test[f'{col}_Card2_mean'] = test[col] / (test.groupby(by= 'card2')[col].transform('mean'))
    test[f'{col}_Card2_mean'] = test[col] / (test.groupby(by= 'card2')[col].transform('std'))

for col in d_cols:
    train[f'{col}_Card3_mean'] = train[col] / (train.groupby(by= 'card3')[col].transform('mean'))
    train[f'{col}_Card3_mean'] = train[col] / (train.groupby(by= 'card3')[col].transform('std'))

    test[f'{col}_Card3_mean'] = test[col] / (test.groupby(by= 'card3')[col].transform('mean'))
    test[f'{col}_Card3_mean'] = test[col] / (test.groupby(by= 'card3')[col].transform('std'))

for col in d_cols:
    train[f'{col}_Card4_mean'] = train[col] / (train.groupby(by= 'card4')[col].transform('mean'))
    train[f'{col}_Card4_mean'] = train[col] / (train.groupby(by= 'card4')[col].transform('std'))

    test[f'{col}_Card4_mean'] = test[col] / (test.groupby(by= 'card4')[col].transform('mean'))
    test[f'{col}_Card4_mean'] = test[col] / (test.groupby(by= 'card4')[col].transform('std'))


for col in d_cols:
    train[f'{col}_Card5_mean'] = train[col] / (train.groupby(by= 'card5')[col].transform('mean'))
    train[f'{col}_Card5_mean'] = train[col] / (train.groupby(by= 'card5')[col].transform('std'))

    test[f'{col}_Card5_mean'] = test[col] / (test.groupby(by= 'card5')[col].transform('mean'))
    test[f'{col}_Card5_mean'] = test[col] / (test.groupby(by= 'card5')[col].transform('std'))

# Feature Engineering & Standardization (NEED CHANGE)
categorical_cols = id_cols + addr_cols + card_cols + m_cols + ['DeviceType', 'ProductCD', 'P_emaildomain1', 'P_emaildomain2' 'R_emaildomain1', 'R_emaildomain2' 'TransactionID']
numerical_cols = [col for col in train.columns if col not in categorical_cols]

# Numerical & Categorical Data Standardization Pipline
## preprocessing for numerical data
numerical_transformer = StandardScaler()

## preprocessing for categorical data
for col in categorical_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

## bundle preprocessing for both type of data
preprocessor = ColumnTransformer(
    transformers = [('num', numerical_transformer, numerical_cols)]
)

pip = Pipeline(steps = [('preprocessor', preprocessor)])
## preprocessing for training and testing data
pip.fit_transform(train)
pip.transform(test)







# Missing Value



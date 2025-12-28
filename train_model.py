import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression


def main():
    df = pd.read_csv('matches.csv')
    df.columns = df.columns.str.strip().str.lower()

    # keep rows with a clear winner and non-null features
    df = df[~df['match_winner'].isna()]
    df['match_winner'] = df['match_winner'].astype(str).str.strip()
    df = df[df['match_winner'] != '']

    features = ['team1', 'team2', 'venue', 'toss_winner', 'toss_decision']
    df = df.dropna(subset=features)

    X = df[features]
    y = (df['match_winner'] == df['team1']).astype(int)

    cat_cols = features
    preproc = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)])

    clf = Pipeline([
        ('pre', preproc),
        ('lr', LogisticRegression(max_iter=1000))
    ])

    clf.fit(X, y)

    with open('model.pkl', 'wb') as f:
        pickle.dump(clf, f)

    print('Training complete — pipeline saved to model.pkl')


if __name__ == '__main__':
    main()

import pickle
import pandas as pd
import traceback

def main():
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
    except Exception:
        print('ERROR: Failed to load model.pkl')
        traceback.print_exc()
        return

    print('Model type:', type(model))
    print('Has predict:', hasattr(model, 'predict'))

    sample = pd.DataFrame({
        'team1': ['TeamA'],
        'team2': ['TeamB'],
        'venue': ['Some Venue'],
        'toss_winner': ['TeamA'],
        'toss_decision': ['bat']
    })

    try:
        out = model.predict(sample)
        print('Predict output:', out)
    except Exception:
        print('ERROR: model.predict raised an exception')
        traceback.print_exc()

if __name__ == '__main__':
    main()

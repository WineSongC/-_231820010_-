from utils.data_loader import WordleDataLoader

if __name__ == '__main__':
    loader = WordleDataLoader('config/config.yaml')
    print('Processing raw data and saving processed/features...')
    loader.prepare_data(force_reprocess=True)
    print('Done. Files saved to data/processed and data/features.')

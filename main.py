from knn import KNNClassifier
from template_matching import TemplateMatchingMFCC
import os


if __name__ == "__main__":
    # Daftar label sesuai tugas
    LABELS = ["maju", "mundur", "berhenti", "kiri", "kanan"]

    TRAIN_DIR = "data"  # gunakan data/label/*.wav sebagai template
    TEST_DIR = "data_test"  # struktur sama jika ingin uji terpisah

    # Template Matching
    model_template_matching = TemplateMatchingMFCC(TRAIN_DIR, LABELS, 16000)
    model_template_matching.fit()

    # (A) Prediksi satu file contoh:
    contoh_file = "./example/test_kanan.wav"
    pred = model_template_matching.predict(contoh_file)
    print("Prediksi:", pred)

    # (B) Evaluasi batch (jika punya folder uji terpisah):
    if os.path.isdir(TEST_DIR):
        model_template_matching.evaulate(TEST_DIR)
    else:
        print("\n[INFO] Lewati evaluasi karena folder 'data_test/' tidak ada.")

    # Model KNNClassifier
    model_knn = KNNClassifier(TRAIN_DIR, LABELS, 16000)
    model_knn.fit()

    # (A) Prediksi satu file contoh
    contoh_file = "./example/test_kanan.wav"
    pred = model_knn.predict(contoh_file)
    print("Prediksi:", pred)

    # (B) Evaluasi batch (jika punya folder uji terpisah)
    model_knn.evaluate(TEST_DIR)

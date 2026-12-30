from model_prediction import CodePredictor


# Create predictor
predictor = CodePredictor()


# Sample programs for each language
test_samples = {
    "Python": """
def calculate_sum(a, b):
    result = a + b
    return result

print(calculate_sum(10, 20))
""",

    "Java": """
public class Main {
    public static void main(String[] args) {
        int a = 10;
        int b = 20;
        int result = a + b;
        System.out.println(result);
    }
}
""",

    "C": """
#include <stdio.h>

int main() {
    int a = 10;
    int b = 20;
    int result = a + b;

    printf("%d", result);

    return 0;
}
""",

    "C++": """
#include <iostream>
using namespace std;

int main() {
    int a = 10;
    int b = 20;
    int result = a + b;

    cout << result;

    return 0;
}
"""
}


# Test all models
print("\n========== ALL MODELS TEST ==========")

for language, code in test_samples.items():

    print(f"\nTesting {language} Model")

    try:
        result = predictor.predict(
            code=code,
            language=language
        )

        print("Prediction:", result["prediction"])
        print("AI Score:", result["ai_score"])
        print("Human Score:", result["human_score"])

        print("Status: Successful")

    except Exception as error:

        print("Status: Failed")
        print("Error:", error)


print("\n========== ALL MODEL TESTS COMPLETED ==========")
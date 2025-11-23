"""
Simple test script for Qwen Image Edit API
"""
import requests
import json


def test_health():
    """Test health endpoint"""
    print("Testing /health endpoint...")
    response = requests.get("http://localhost:8000/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


def test_model_info():
    """Test model info endpoint"""
    print("Testing /model/info endpoint...")
    response = requests.get("http://localhost:8000/model/info")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


def test_edit_with_url():
    """Test image edit with URL"""
    print("Testing /v1/edit endpoint with URL...")

    # Example image URL (replace with your own)
    image_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"

    payload = {
        "prompt": "请详细描述这张图片的内容",
        "image_url": image_url,
        "max_new_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9
    }

    response = requests.post(
        "http://localhost:8000/v1/edit",
        json=payload
    )

    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    print()


def test_edit_with_file():
    """Test image edit with file upload"""
    print("Testing /v1/edit/upload endpoint...")

    # Replace with your image file path
    image_path = "test_image.jpg"

    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            data = {
                "prompt": "请描述这张图片",
                "max_new_tokens": 512,
                "temperature": 0.7,
                "top_p": 0.9
            }

            response = requests.post(
                "http://localhost:8000/v1/edit/upload",
                files=files,
                data=data
            )

        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        print()

    except FileNotFoundError:
        print(f"Image file not found: {image_path}")
        print("Skipping file upload test.")
        print()


if __name__ == "__main__":
    print("=" * 50)
    print("Qwen Image Edit API Test Script")
    print("=" * 50)
    print()

    try:
        # Test basic endpoints
        test_health()
        test_model_info()

        # Test image editing
        test_edit_with_url()
        # test_edit_with_file()  # Uncomment if you have a test image

        print("=" * 50)
        print("All tests completed!")
        print("=" * 50)

    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to API server.")
        print("Make sure the server is running at http://localhost:8000")
    except Exception as e:
        print(f"Error: {str(e)}")

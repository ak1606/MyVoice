"""
MyVoice Test Script
Run this script to test the API endpoints.

Usage:
    python test_api.py

Make sure the server is running before executing this script.
"""

import requests
import os
import sys
from pathlib import Path

API_URL = "http://localhost:8000"


def check_server():
    """Check if the server is running."""
    print("=" * 60)
    print("Checking server status...")
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.ok:
            print("✅ Server is running!")
            return True
        else:
            print("❌ Server returned error")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running. Start it with: python main.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_enroll_voice(user_id: str, audio_path: str):
    """Test voice enrollment endpoint."""
    print("\n" + "=" * 60)
    print(f"Testing voice enrollment for user: {user_id}")
    print(f"Audio file: {audio_path}")
    
    if not os.path.exists(audio_path):
        print(f"❌ Audio file not found: {audio_path}")
        return False
    
    try:
        with open(audio_path, "rb") as f:
            response = requests.post(
                f"{API_URL}/enroll-voice",
                data={"user_id": user_id},
                files={"audio": ("sample.wav", f, "audio/wav")}
            )
        
        if response.ok:
            data = response.json()
            print("✅ Enrollment successful!")
            print(f"   Message: {data.get('message')}")
            print(f"   Embedding path: {data.get('embedding_path')}")
            return True
        else:
            print(f"❌ Enrollment failed: {response.status_code}")
            print(f"   Error: {response.json()}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_check_voice(user_id: str):
    """Test voice check endpoint."""
    print("\n" + "=" * 60)
    print(f"Checking voice enrollment for user: {user_id}")
    
    try:
        response = requests.get(f"{API_URL}/check-voice/{user_id}")
        
        if response.ok:
            data = response.json()
            status = "✅ Enrolled" if data.get("enrolled") else "❌ Not enrolled"
            print(f"   Status: {status}")
            print(f"   Has embedding: {data.get('has_embedding')}")
            print(f"   Has reference audio: {data.get('has_reference_audio')}")
            return data.get("enrolled")
        else:
            print(f"❌ Check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_translate_speech(user_id: str, audio_path: str, source_lang: str, target_lang: str):
    """Test speech translation endpoint."""
    print("\n" + "=" * 60)
    print(f"Testing speech translation")
    print(f"   User: {user_id}")
    print(f"   Audio: {audio_path}")
    print(f"   Languages: {source_lang} -> {target_lang}")
    
    if not os.path.exists(audio_path):
        print(f"❌ Audio file not found: {audio_path}")
        return False
    
    try:
        with open(audio_path, "rb") as f:
            response = requests.post(
                f"{API_URL}/translate-speech-json",
                data={
                    "user_id": user_id,
                    "source_language": source_lang,
                    "target_language": target_lang
                },
                files={"audio": ("speech.wav", f, "audio/wav")}
            )
        
        if response.ok:
            data = response.json()
            print("✅ Translation successful!")
            print(f"\n   Original text: {data.get('original_text')}")
            print(f"\n   Translated text: {data.get('translated_text')}")
            print(f"\n   Audio URL: {data.get('audio_url')}")
            
            # Download the audio
            audio_url = f"{API_URL}{data.get('audio_url')}"
            audio_response = requests.get(audio_url)
            
            if audio_response.ok:
                output_path = Path("test_output_translated.wav")
                with open(output_path, "wb") as out:
                    out.write(audio_response.content)
                print(f"\n   ✅ Audio saved to: {output_path.absolute()}")
            
            return True
        else:
            print(f"❌ Translation failed: {response.status_code}")
            print(f"   Error: {response.json()}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_list_users():
    """Test list users endpoint."""
    print("\n" + "=" * 60)
    print("Listing enrolled users")
    
    try:
        response = requests.get(f"{API_URL}/list-users")
        
        if response.ok:
            data = response.json()
            print(f"   Total users: {data.get('count')}")
            for user in data.get("users", []):
                print(f"   - {user.get('user_id')} (has audio: {user.get('has_reference_audio')})")
            return True
        else:
            print(f"❌ Failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_supported_languages():
    """Test supported languages endpoint."""
    print("\n" + "=" * 60)
    print("Getting supported languages")
    
    try:
        response = requests.get(f"{API_URL}/supported-languages")
        
        if response.ok:
            data = response.json()
            print("\n   Speech-to-Text languages:")
            stt_langs = list(data.get("speech_to_text", {}).keys())[:10]
            print(f"   {', '.join(stt_langs)}... and more")
            
            print("\n   TTS languages:")
            tts_langs = data.get("text_to_speech", [])[:10]
            print(f"   {', '.join(tts_langs)}... and more")
            return True
        else:
            print(f"❌ Failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_delete_voice(user_id: str):
    """Test delete voice endpoint."""
    print("\n" + "=" * 60)
    print(f"Deleting voice profile for user: {user_id}")
    
    try:
        response = requests.delete(f"{API_URL}/delete-voice/{user_id}")
        
        if response.ok:
            data = response.json()
            print(f"✅ Deleted: {data.get('message')}")
            return True
        else:
            print(f"❌ Delete failed: {response.status_code}")
            print(f"   Error: {response.json()}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("MyVoice API Test Suite")
    print("=" * 60)
    
    # Check server
    if not check_server():
        print("\n⚠️  Please start the server first: python main.py")
        sys.exit(1)
    
    # Test supported languages
    test_supported_languages()
    
    # Test list users
    test_list_users()
    
    # Interactive test mode
    print("\n" + "=" * 60)
    print("Interactive Testing")
    print("=" * 60)
    print("\nTo run a complete test, you need audio files.")
    print("Provide paths to your audio files when prompted.\n")
    
    run_interactive = input("Run interactive tests? (y/n): ").strip().lower()
    
    if run_interactive == 'y':
        # Get test parameters
        user_id = input("\nEnter test user ID (default: test_user): ").strip() or "test_user"
        
        # Voice enrollment
        enroll_audio = input("Path to voice enrollment audio (2-5 min sample): ").strip()
        if enroll_audio and os.path.exists(enroll_audio):
            test_enroll_voice(user_id, enroll_audio)
            test_check_voice(user_id)
        else:
            print("Skipping enrollment test (no valid audio path)")
        
        # Speech translation
        translate_audio = input("\nPath to speech audio to translate: ").strip()
        source_lang = input("Source language (default: english): ").strip() or "english"
        target_lang = input("Target language (default: spanish): ").strip() or "spanish"
        
        if translate_audio and os.path.exists(translate_audio):
            # Check if user is enrolled
            if test_check_voice(user_id):
                test_translate_speech(user_id, translate_audio, source_lang, target_lang)
            else:
                print("⚠️  User not enrolled. Please enroll first.")
        else:
            print("Skipping translation test (no valid audio path)")
        
        # Cleanup option
        cleanup = input(f"\nDelete test voice profile for '{user_id}'? (y/n): ").strip().lower()
        if cleanup == 'y':
            test_delete_voice(user_id)
    
    print("\n" + "=" * 60)
    print("Test suite completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

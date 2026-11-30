import h5py
import json

model_path = 'models/mobilenetv2_confidence.h5'


def patch_keras_version(file_path):
    try:
        with h5py.File(file_path, 'a') as f:
            if 'model_config' in f.attrs:
                # Load the internal configuration string
                config = json.loads(f.attrs['model_config'])

                def fix_layer(obj):
                    if isinstance(obj, dict):
                        # Fix 1: The InputLayer mismatch
                        if 'config' in obj:
                            if 'batch_shape' in obj['config']:
                                obj['config']['batch_input_shape'] = obj['config'].pop('batch_shape')

                        # Fix 2: The DTypePolicy mismatch
                        for key, value in list(obj.items()):
                            if key == 'dtype' and isinstance(value, dict) and value.get('class_name') == 'DTypePolicy':
                                # Extract the simple string (e.g., 'float32') and replace the dictionary
                                actual_dtype = value.get('config', {}).get('name', 'float32')
                                obj[key] = actual_dtype
                                print(f"🔧 Patched DTypePolicy to '{actual_dtype}'")
                            else:
                                # Keep digging deeper into the dictionary
                                fix_layer(value)

                    elif isinstance(obj, list):
                        for item in obj:
                            fix_layer(item)

                print("Scanning model configuration...")
                fix_layer(config)

                # Save the modified config back to the file
                f.attrs['model_config'] = json.dumps(config).encode('utf-8')
                print("✅ Successfully patched ALL H5 metadata for Keras 2 compatibility!")
            else:
                print("❌ 'model_config' not found in file attributes.")
    except Exception as e:
        print(f"❌ Patching failed: {e}")


patch_keras_version(model_path)
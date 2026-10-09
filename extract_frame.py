# pyrefly: ignore [missing-import]
import imageio

try:
    reader = imageio.get_reader('media/videos/test_user_code/480p15/ParallelSpikeTrains.mp4')
    # Get total frames
    num_frames = reader.get_meta_data().get('nframes', 0)
    print(f"Total frames: {num_frames}")
    
    # We want to find a frame during the spike train loop
    # Let's extract frame 80 (approx 5.3s) and frame 120 (approx 8.0s)
    for frame_idx in [60, 80, 100, 120]:
        if frame_idx < num_frames:
            frame = reader.get_data(frame_idx)
            imageio.imwrite(f'frame_{frame_idx}.png', frame)
            print(f"Saved frame_{frame_idx}.png")
except Exception as e:
    print(f"Error: {e}")

"""
This code uses the trained model's outputs and converts them into a MIDI file.
"""
import argparse
import torch
import numpy as np
from tqdm import tqdm
import data_loader.data_loaders as module_data
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
import pretty_midi
from parse_config import ConfigParser
from download import process_single_wav


def main(config):
    logger = config.get_logger('test')

    # build model architecture
    model = config.init_obj('arch', module_arch)
    logger.info(model)

    # get function handles of loss and metrics
    loss_fn = getattr(module_loss, config['loss'])
    metric_fns = [getattr(module_metric, met) for met in config['metrics']]

    logger.info('Loading checkpoint: {} ...'.format(config.resume))
    checkpoint = torch.load(config.resume, weights_only=False)
    state_dict = checkpoint['state_dict']
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)

    # prepare model for testing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    #read data from file

    #file_path = "data/CSD/korean/wav/kr003b.wav"
    file_path = "eecs351-test2-audio.wav"
    file_name = file_path.split('/')[-1].split('.')[0]
    wav_data = process_single_wav(file_path)
    # convert wav_data to torch tensor
    wav_data = np.array(wav_data, dtype=np.float32)
    wav_data = torch.from_numpy(wav_data)
    wav_data = wav_data.unsqueeze(2)
    wav_data = wav_data.to(device)
    print(wav_data.shape)
    sequences = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(wav_data)):
            data = data.to(device)
            output = model(torch.unsqueeze(data, 0))

            #
            # save sample images, or do something with output here
            #

            pred = torch.argmax(output, dim=1)
            print(pred)
            sequences.append(pred)
            print(pred)
    sequences = torch.cat(sequences, dim=0)
    # convert sequences to MIDI file

    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program('Acoustic Grand Piano'))
    last_note = 0
    ongoing_note = False
    note_start = 0
    seconds_per_step = 1/14
    #if the note changes:
    #   if there is an ongoing note:
    #       create a pretty_midi.Note with the last_note, note_start, and current time
    #   if the new note is not 0:
    #       set ongoing_note to True and note_start to current time
    #   else:
    #       set ongoing_note to False
    for i, note_number in enumerate(sequences):
        print("processing note", note_number, "at step", i)
        if note_number != last_note:
            if ongoing_note:
                print("adding note", last_note, "from", note_start, "to", i * seconds_per_step)
                note = pretty_midi.Note(
                    velocity=100,
                    pitch=int(last_note),
                    start=note_start,
                    end=i * seconds_per_step
                )
                piano.notes.append(note)
            if note_number != 0:
                ongoing_note = True
                note_start = i * seconds_per_step
            else:
                ongoing_note = False
            last_note = note_number
    #catch the last note if there is one
    if ongoing_note:
        note = pretty_midi.Note(
            velocity=100,
            pitch=int(last_note),
            start=note_start,
            end=len(sequences[0]) * seconds_per_step
        )
        piano.notes.append(note)
    midi.instruments.append(piano)
    midi.get_piano_roll()
    #display piano roll with matplotlib
    import matplotlib.pyplot as plt
    piano_roll = midi.get_piano_roll()
    plt.imshow(piano_roll, aspect='auto', origin='lower')
    plt.show()
    midi.write(f'zmidifiles/{file_name}.mid')



if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')

    config = ConfigParser.from_args(args)
    main(config)
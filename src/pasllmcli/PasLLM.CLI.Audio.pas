(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.CLI.Audio;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.Language;

function PasLLMReadWAV(const aFile:string):TPasLLMLanguageAudio;

implementation

uses Classes,SysUtils,Math,PasLLM.Audio,PasLLM.Audio.Codec,PasLLM.Audio.Resample;

// Read an audio file of any supported format as mono at its own rate.
function PasLLMReadWAV(const aFile:string):TPasLLMLanguageAudio;
var Audio,Window:TPasLLMAudioSamples;
    Channel:TPasLLMInt32;
    Index:TPasLLMSizeInt;
begin

 result:=Default(TPasLLMLanguageAudio);
 Audio:=PasLLMLoadAudioFile(aFile);
 if (Audio.Frames<1) or (Audio.SampleRate>768000) then begin
  raise EReadError.Create('Expected audio with at least one frame at a rate of at most 768 kHz');
 end;

 // One Gemma audio input covers up to thirty seconds: only its time window is mixed down.
 Window.SampleRate:=Audio.SampleRate;
 Window.Channels:=Audio.Channels;
 Window.Frames:=Min(Audio.Frames,TPasLLMInt64(Audio.SampleRate)*30);
 SetLength(Window.Samples,Window.Frames*Window.Channels);
 for Channel:=0 to Audio.Channels-1 do begin
  Move(Audio.Samples[Channel*Audio.Frames],Window.Samples[Channel*Window.Frames],Window.Frames*SizeOf(TPasLLMFloat));
 end;
 Audio.Samples:=nil;
 Window:=PasLLMAudioRemix(Window,1);

 for Index:=0 to length(Window.Samples)-1 do begin
  if IsNan(Window.Samples[Index]) or IsInfinite(Window.Samples[Index]) then begin
   raise EReadError.Create('Non-finite audio sample');
  end;
 end;
 result.SampleRate:=Window.SampleRate;
 result.Samples:=Window.Samples;

end;

end.
